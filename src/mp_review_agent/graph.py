"""The same review agent as a LangGraph graph, with an optional manager approval step.

The nodes repeat the loop in agent.py step for step and share its prompt, tools, decision parser
and guard, so the two engines can be compared on the same eval:

    START → model ─┬─ tool calls ─→ tools ─→ model (until the step limit)
                   └─ submit ─────→ check ─┬─ rule broken, first try → model (with the problems)
                                           └─ accepted or blocked ───→ finalize → manager? → END

What the graph adds is the manager step. With `hitl=True` and a checkpointer, a review that needs a
person stops at `manager` (LangGraph interrupt). The state is saved, so the manager can look at the
draft hours later, from another process, and approve, edit or reject it; the graph then resumes from
that point. Without `hitl` the graph ends after `finalize`, like the loop.
"""

import json
import operator
import time
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import guard
from .agent import (
    SYSTEM_PROMPT,
    TOOLS,
    AgentResult,
    Decision,
    Llm,
    Review,
    _response,
    format_review,
    parse_decision,
    run_tool,
)
from .llm import FunctionCall, LlmError

NUDGE = "Вызови один из инструментов."
BLOCKED_NOTE = " Ответ не прошёл проверку, нужен менеджер."
MANAGER_ACTIONS = ("approve", "edit", "reject")


class State(TypedDict, total=False):
    review: dict[str, Any]  # Review as a dict: the state is saved by the checkpointer
    meta: dict[str, Any]  # where the review came from (marketplace, review id), for publishing later
    contents: Annotated[list[dict[str, Any]], operator.add]  # the model's history, Gemini format
    sources: Annotated[list[str], operator.add]  # texts the reply's numbers may come from
    trace: Annotated[list[dict[str, Any]], operator.add]
    calls: list[dict[str, Any]]  # the last model turn's function calls
    step: int
    submissions: int
    decision: dict[str, Any] | None
    first_violations: list[dict[str, str]]
    violations: list[dict[str, str]]
    guard_retries: int
    accepted: bool
    blocked: bool
    error: str | None
    model: str | None
    input_tokens: int
    output_tokens: int
    manager: dict[str, Any] | None


class GraphAgent:
    def __init__(
        self,
        llm: Llm,
        max_steps: int = 6,
        clock=time.monotonic,
        checkpointer=None,
        hitl: bool = False,
    ) -> None:
        if hitl and checkpointer is None:
            raise ValueError("для шага менеджера нужен checkpointer: состояние ждёт его решения")
        self.llm = llm
        self.max_steps = max_steps
        self.clock = clock
        self.hitl = hitl
        self.graph = self._build().compile(checkpointer=checkpointer)

    # ---- graph -------------------------------------------------------------------------------

    def _build(self) -> StateGraph:
        g = StateGraph(State)
        g.add_node("model", self._model)
        g.add_node("tools", self._tools)
        g.add_node("check", self._check)
        g.add_node("finalize", self._finalize)
        g.add_node("manager", self._manager)
        g.add_edge(START, "model")
        g.add_conditional_edges("model", self._after_model, ["tools", "check", "finalize"])
        g.add_conditional_edges("tools", self._after_tools, ["model", "finalize"])
        g.add_conditional_edges("check", self._after_check, ["model", "finalize"])
        g.add_conditional_edges("finalize", self._after_finalize, ["manager", END])
        g.add_edge("manager", END)
        return g

    def _model(self, state: State) -> dict[str, Any]:
        step = state.get("step", 0) + 1
        last = step == self.max_steps
        try:
            turn = self.llm.generate(
                system=SYSTEM_PROMPT,
                contents=state["contents"],
                tools=TOOLS,
                allowed=["submit_decision"] if last else None,
            )
        except LlmError as e:
            return {"error": f"{e.kind}: {e}"}
        return {
            "step": step,
            "model": turn.model,
            "input_tokens": state.get("input_tokens", 0) + turn.input_tokens,
            "output_tokens": state.get("output_tokens", 0) + turn.output_tokens,
            "contents": [turn.content],
            "calls": [{"name": c.name, "args": c.args, "id": c.id} for c in turn.calls],
        }

    @staticmethod
    def _after_model(state: State) -> str:
        if state.get("error"):
            return "finalize"
        if any(c["name"] == "submit_decision" for c in state.get("calls") or []):
            return "check"
        return "tools"

    def _run_calls(self, state: State) -> tuple[list[dict], list[str], list[dict]]:
        """Runs the turn's tool calls except submit_decision: answers, new sources, trace rows."""
        review = Review(**state["review"])
        answers, sources, trace = [], [], []
        for c in state.get("calls") or []:
            if c["name"] == "submit_decision":
                continue
            call = FunctionCall(c["name"], c["args"], c.get("id"))
            t0 = self.clock()
            result = run_tool(call, review)
            sources.append(json.dumps(result, ensure_ascii=False))
            trace.append(
                {
                    "step": state["step"],
                    "tool": call.name,
                    "args": call.args,
                    "result": result,
                    "ms": round((self.clock() - t0) * 1000),
                }
            )
            answers.append(_response(call, result))
        return answers, sources, trace

    def _tools(self, state: State) -> dict[str, Any]:
        answers, sources, trace = self._run_calls(state)
        message = {"role": "user", "parts": answers or [{"text": NUDGE}]}
        return {"contents": [message], "sources": sources, "trace": trace}

    def _after_tools(self, state: State) -> str:
        return "finalize" if state["step"] >= self.max_steps else "model"

    def _check(self, state: State) -> dict[str, Any]:
        answers, sources, trace = self._run_calls(state)
        submits = [c for c in state["calls"] if c["name"] == "submit_decision"]
        submissions = state.get("submissions", 0) + 1
        decision, problems = parse_decision(submits[-1]["args"])
        if not problems:
            problems = guard.check(decision.reply, [*state["sources"], *sources])
        found = [p.as_dict() for p in problems]
        last_submit = submits[-1]["args"]
        step = state["step"]
        trace.append({"step": step, "tool": "submit_decision", "args": last_submit, "violations": found})
        update: dict[str, Any] = {
            "submissions": submissions,
            "decision": asdict(decision),
            "violations": found,
            "sources": sources,
            "trace": trace,
        }
        if submissions == 1:
            update["first_violations"] = found
        if not problems:
            update["accepted"] = True
        elif submissions > 1 or state["step"] >= self.max_steps:
            update["blocked"] = True
        else:
            update["guard_retries"] = state.get("guard_retries", 0) + 1
            rejection = {
                "accepted": False,
                "problems": [p.detail for p in problems],
                "next": "Исправь ответ по этим замечаниям и снова вызови submit_decision.",
            }
            for c in submits:
                answers.append(_response(FunctionCall(c["name"], c["args"], c.get("id")), rejection))
            update["contents"] = [{"role": "user", "parts": answers}]
        return update

    @staticmethod
    def _after_check(state: State) -> str:
        return "finalize" if state.get("accepted") or state.get("blocked") else "model"

    @staticmethod
    def _finalize(state: State) -> dict[str, Any]:
        update: dict[str, Any] = {}
        blocked = state.get("blocked", False)
        if not state.get("error") and not state.get("accepted") and not blocked:
            # the step limit ran out
            if state.get("decision") is None:
                update["error"] = "агент не вызвал submit_decision"
            else:
                blocked = update["blocked"] = True
        if blocked and state.get("decision"):
            d = dict(state["decision"])
            d["needs_human"] = True
            d["reason"] = (d["reason"] + BLOCKED_NOTE).strip()
            update["decision"] = d
        return update

    def _after_finalize(self, state: State) -> str:
        d = state.get("decision")
        if self.hitl and not state.get("error") and d and d["needs_human"]:
            return "manager"
        return END

    @staticmethod
    def _manager(state: State) -> dict[str, Any]:
        d = state["decision"]
        answer = interrupt(
            {
                "review": state["review"]["text"],
                "nm_id": state["review"].get("nm_id"),
                "draft": d["reply"],
                "reason": d["reason"],
                "blocked": state.get("blocked", False),
                "violations": state.get("violations") or [],
            }
        )
        action = (answer or {}).get("action")
        if action not in MANAGER_ACTIONS:
            raise ValueError(f"решение менеджера: одно из {MANAGER_ACTIONS}, пришло {action!r}")
        reply = d["reply"]
        if action == "edit":
            reply = str(answer.get("reply") or "").strip()
            if not reply:
                raise ValueError("для edit нужен текст ответа")
        warnings = [] if action == "reject" else guard.check(reply, state["sources"])
        manager = {
            "action": action,
            "reply": None if action == "reject" else reply,
            "by": answer.get("by"),
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            # the manager is a person, so the guard only warns here
            "warnings": [p.as_dict() for p in warnings],
        }
        return {"manager": manager}

    # ---- running -----------------------------------------------------------------------------

    def run(self, review: Review, thread_id: str | None = None, meta: dict | None = None) -> AgentResult:
        """Runs the graph on one review. With hitl the run may stop at the manager step: see pending()."""
        started = self.clock()
        prompt = format_review(review)
        start: State = {
            "review": asdict(review),
            "meta": meta or {},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "sources": [prompt],
            "trace": [],
        }
        out = self.graph.invoke(start, self._config(thread_id or review.id or uuid.uuid4().hex))
        res = to_result(out)
        res.latency_ms = round((self.clock() - started) * 1000)
        return res

    def pending(self) -> list[dict[str, Any]]:
        """Reviews waiting for the manager: thread id, the draft and why a person is needed."""
        checkpointer = self.graph.checkpointer
        if checkpointer is None:
            return []
        threads = dict.fromkeys(t.config["configurable"]["thread_id"] for t in checkpointer.list(None))
        waiting = []
        for thread_id in threads:
            snap = self.graph.get_state(self._config(thread_id))
            for intr in snap.interrupts:
                waiting.append({"thread_id": thread_id, "meta": snap.values.get("meta") or {}, **intr.value})
        return waiting

    def resolve(self, thread_id: str, action: str, reply: str | None = None, by: str | None = None) -> State:
        """The manager's decision for a waiting review; returns the final state (decision, manager, meta)."""
        config = self._config(thread_id)
        if not self.graph.get_state(config).interrupts:
            raise KeyError(f"отзыв {thread_id} не ждёт менеджера")
        return self.graph.invoke(Command(resume={"action": action, "reply": reply, "by": by}), config)

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 64}


def to_result(state: dict[str, Any]) -> AgentResult:
    d = state.get("decision")
    return AgentResult(
        decision=Decision(**d) if d else None,
        trace=list(state.get("trace") or []),
        first_violations=list(state.get("first_violations") or []),
        violations=list(state.get("violations") or []),
        guard_retries=state.get("guard_retries", 0),
        blocked=state.get("blocked", False),
        steps=state.get("step", 0),
        input_tokens=state.get("input_tokens", 0),
        output_tokens=state.get("output_tokens", 0),
        model=state.get("model"),
        error=state.get("error"),
    )


def open_queue(llm: Llm, path: str) -> GraphAgent:
    """A graph agent whose waiting reviews are kept in a SQLite file between runs."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    conn = sqlite3.connect(path, check_same_thread=False)
    return GraphAgent(llm, checkpointer=SqliteSaver(conn), hitl=True)
