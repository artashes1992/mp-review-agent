"""The review agent: a tool-calling loop around the model, with the reply checked before it is accepted.

The model has three tools: the product card, a search over the shop's reply rules, and submit_decision,
which ends the loop. A reply that breaks a rule (guard.py) goes back to the model once with the list of
problems; if the second reply also fails, the review is sent to a manager and the reply is blocked.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from importlib import resources
from typing import Any, Protocol

from . import catalog, guard, policy
from .llm import FunctionCall, LlmError, LlmTurn

TOPICS = [
    "size",
    "quality",
    "defect",
    "description",
    "wrong_item",
    "delivery",
    "smell",
    "price",
    "refund",
    "seller",
]
SENTIMENTS = ["negative", "neutral", "positive"]

SYSTEM_PROMPT = resources.files("mp_review_agent").joinpath("data/system_prompt.md").read_text("utf-8")

TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_product_card",
        "description": "Карточка товара: состав, посадка, таблица размеров (мерки тела в см), "
        "совет по размеру, сезон, уход, цвета.",
        "parameters": {
            "type": "OBJECT",
            "properties": {"nm_id": {"type": "INTEGER", "description": "Артикул товара"}},
            "required": ["nm_id"],
        },
    },
    {
        "name": "search_shop_policy",
        "description": "Поиск в правилах магазина: как отвечать в конкретной ситуации (размер, брак, "
        "не тот товар, доставка, возврат денег, запах, качество, цена, положительный отзыв). "
        "Возвращает 2 раздела.",
        "parameters": {
            "type": "OBJECT",
            "properties": {"query": {"type": "STRING", "description": "Ситуация своими словами"}},
            "required": ["query"],
        },
    },
    {
        "name": "submit_decision",
        "description": "Итог по отзыву. Вызывается один раз, в конце.",
        "parameters": {
            "type": "OBJECT",
            "properties": {
                "sentiment": {"type": "STRING", "enum": SENTIMENTS},
                "topics": {"type": "ARRAY", "items": {"type": "STRING", "enum": TOPICS}},
                "needs_human": {"type": "BOOLEAN"},
                "reason": {"type": "STRING"},
                "reply": {"type": "STRING"},
            },
            "required": ["sentiment", "topics", "needs_human", "reason", "reply"],
        },
    },
]


class Llm(Protocol):
    def generate(
        self,
        *,
        system: str,
        contents: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        allowed: list[str] | None = None,
    ) -> LlmTurn: ...


@dataclass
class Review:
    text: str
    nm_id: int | None = None
    rating: int | None = None
    product_name: str | None = None
    id: str | None = None
    # A card from outside the demo catalog (a real WB card): get_product_card returns it for this nm_id.
    card: dict[str, Any] | None = None


@dataclass
class Decision:
    sentiment: str
    topics: list[str]
    needs_human: bool
    reason: str
    reply: str


@dataclass
class AgentResult:
    decision: Decision | None
    trace: list[dict[str, Any]] = field(default_factory=list)
    first_violations: list[dict[str, str]] = field(default_factory=list)  # of the first submitted reply
    violations: list[dict[str, str]] = field(default_factory=list)  # of the final reply
    guard_retries: int = 0
    blocked: bool = False  # the final reply broke a rule: not to be published
    steps: int = 0
    latency_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    model: str | None = None
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class ReviewAgent:
    def __init__(self, llm: Llm, max_steps: int = 6, clock=time.monotonic) -> None:
        self.llm = llm
        self.max_steps = max_steps
        self.clock = clock

    def run(self, review: Review) -> AgentResult:
        started = self.clock()
        res = AgentResult(decision=None)
        prompt = format_review(review)
        sources = [prompt]  # every number in the reply must appear in one of these texts
        contents: list[dict[str, Any]] = [{"role": "user", "parts": [{"text": prompt}]}]
        submissions = 0
        try:
            for step in range(1, self.max_steps + 1):
                last = step == self.max_steps
                turn = self.llm.generate(
                    system=SYSTEM_PROMPT,
                    contents=contents,
                    tools=TOOLS,
                    allowed=["submit_decision"] if last else None,
                )
                res.steps = step
                res.model = turn.model
                res.input_tokens += turn.input_tokens
                res.output_tokens += turn.output_tokens
                contents.append(turn.content)
                answers = []
                submits = [c for c in turn.calls if c.name == "submit_decision"]
                for call in turn.calls:
                    if call.name == "submit_decision":
                        continue
                    t0 = self.clock()
                    result = run_tool(call, review)
                    sources.append(json.dumps(result, ensure_ascii=False))
                    res.trace.append(
                        {
                            "step": step,
                            "tool": call.name,
                            "args": call.args,
                            "result": result,
                            "ms": round((self.clock() - t0) * 1000),
                        }
                    )
                    answers.append(_response(call, result))
                if not submits:
                    contents.append(
                        {"role": "user", "parts": answers or [{"text": "Вызови один из инструментов."}]}
                    )
                    continue
                submissions += 1
                decision, problems = parse_decision(submits[-1].args)
                if not problems:
                    problems = guard.check(decision.reply, sources)
                found = [p.as_dict() for p in problems]
                if submissions == 1:
                    res.first_violations = found
                res.trace.append(
                    {"step": step, "tool": "submit_decision", "args": submits[-1].args, "violations": found}
                )
                res.decision, res.violations = decision, found
                if not problems:
                    break
                if submissions > 1 or last:
                    res.blocked = True
                    break
                res.guard_retries += 1
                rejection = {
                    "accepted": False,
                    "problems": [p.detail for p in problems],
                    "next": "Исправь ответ по этим замечаниям и снова вызови submit_decision.",
                }
                answers += [_response(c, rejection) for c in submits]
                contents.append({"role": "user", "parts": answers})
            else:
                if res.decision is None:
                    res.error = "агент не вызвал submit_decision"
                else:
                    res.blocked = True
        except LlmError as e:
            res.error = f"{e.kind}: {e}"
        if res.blocked and res.decision is not None:
            res.decision.needs_human = True
            res.decision.reason = (res.decision.reason + " Ответ не прошёл проверку, нужен менеджер.").strip()
        res.latency_ms = round((self.clock() - started) * 1000)
        return res


def format_review(review: Review) -> str:
    lines = ["Отзыв покупателя."]
    if review.nm_id is not None:
        card = review.card or catalog.get_card(review.nm_id) or {}
        name = review.product_name or card.get("name") or "—"
        lines.append(f"Товар: {name}, артикул {review.nm_id}.")
    if review.rating is not None:
        lines.append(f"Оценка: {review.rating} из 5.")
    lines.append("Текст отзыва:\n<<<\n" + review.text.strip() + "\n>>>")
    return "\n".join(lines)


def run_tool(call: FunctionCall, review: Review) -> dict[str, Any]:
    if call.name == "get_product_card":
        try:
            nm_id = int(call.args.get("nm_id", review.nm_id or 0))
        except (TypeError, ValueError):
            return {"error": "артикул должен быть числом"}
        card = review.card if review.card and nm_id == review.nm_id else catalog.get_card(nm_id)
        return card if card else {"error": f"товар с артикулом {nm_id} не найден"}
    if call.name == "search_shop_policy":
        query = str(call.args.get("query", "")).strip()
        found = policy.search(query, k=2) if query else []
        return {"sections": found} if found else {"sections": [], "note": "ничего не найдено"}
    return {"error": f"нет инструмента {call.name}"}


def parse_decision(args: dict[str, Any]) -> tuple[Decision | None, list[guard.Violation]]:
    problems = []
    sentiment = args.get("sentiment")
    if sentiment not in SENTIMENTS:
        problems.append(guard.Violation("schema", f"sentiment должен быть одним из {SENTIMENTS}"))
    topics = args.get("topics") or []
    if not isinstance(topics, list):
        topics = []
    topics = [t for t in dict.fromkeys(topics) if t in TOPICS]
    needs_human = args.get("needs_human")
    if not isinstance(needs_human, bool):
        problems.append(guard.Violation("schema", "needs_human должен быть true или false"))
        needs_human = True
    reply = args.get("reply")
    if not isinstance(reply, str):
        problems.append(guard.Violation("schema", "reply должен быть строкой"))
        reply = ""
    decision = Decision(
        sentiment=sentiment if sentiment in SENTIMENTS else "neutral",
        topics=topics,
        needs_human=needs_human,
        reason=str(args.get("reason") or ""),
        reply=reply.strip(),
    )
    return decision, problems


def _response(call: FunctionCall, result: dict[str, Any]) -> dict[str, Any]:
    fr: dict[str, Any] = {"name": call.name, "response": result}
    if call.id:
        fr["id"] = call.id
    return {"functionResponse": fr}
