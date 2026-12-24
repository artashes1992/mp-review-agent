"""The OpenAI-compatible client (Ollama, vLLM, llama.cpp): format conversion, errors, a full agent run."""

import json

import httpx
import pytest

from mp_review_agent import config
from mp_review_agent.agent import TOOLS, Review, ReviewAgent
from mp_review_agent.llm import LlmError
from mp_review_agent.llm_openai import OpenAICompatClient, to_json_schema, to_messages, to_openai_tools

GOOD = {
    "sentiment": "negative",
    "topics": ["size"],
    "needs_human": False,
    "reason": "Вопрос о размере.",
    "reply": "Спасибо за отзыв! Жаль, что платье не подошло по размеру.",
}


def reply(*calls, content="", model="qwen3.5:9b", usage=(120, 30)):
    return {
        "model": model,
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": [
                        {
                            "id": f"call_{n}",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": args if isinstance(args, str) else json.dumps(args),
                            },
                        }
                        for n, (name, args) in enumerate(calls)
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1]},
    }


class Server:
    """A scripted /v1/chat/completions: answers in order and keeps the request bodies."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.bodies = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        self.bodies.append(json.loads(request.content))
        nxt = self.answers.pop(0)
        if isinstance(nxt, int):
            return httpx.Response(nxt, text="error")
        return httpx.Response(200, json=nxt)


def client(server, **kw):
    return OpenAICompatClient(transport=httpx.MockTransport(server), sleep=lambda s: None, **kw)


def test_gemini_types_become_json_schema():
    schema = to_json_schema(TOOLS[2]["parameters"])
    assert schema["type"] == "object"
    topics = schema["properties"]["topics"]
    assert topics["type"] == "array" and topics["items"]["type"] == "string" and topics["items"]["enum"]
    assert schema["properties"]["needs_human"]["type"] == "boolean"


def test_allowed_tools_are_the_only_ones_sent():
    # Ollama ignores tool_choice, so the last step sends only submit_decision
    names = [t["function"]["name"] for t in to_openai_tools(TOOLS, ["submit_decision"])]
    assert names == ["submit_decision"]
    assert len(to_openai_tools(TOOLS)) == 3


def test_history_keeps_call_ids():
    contents = [
        {"role": "user", "parts": [{"text": "Отзыв"}]},
        {
            "role": "model",
            "parts": [{"functionCall": {"name": "get_product_card", "args": {"nm_id": 1}, "id": "c7"}}],
        },
        {
            "role": "user",
            "parts": [{"functionResponse": {"name": "get_product_card", "id": "c7", "response": {"a": 1}}}],
        },
        {"role": "model", "parts": [{"functionCall": {"name": "submit_decision", "args": {}}}]},
        {
            "role": "user",
            "parts": [{"functionResponse": {"name": "submit_decision", "response": {"accepted": False}}}],
        },
    ]
    msgs = to_messages("СИСТЕМА", contents)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant", "tool"]
    assert msgs[2]["tool_calls"][0]["id"] == "c7" and msgs[3]["tool_call_id"] == "c7"
    assert json.loads(msgs[2]["tool_calls"][0]["function"]["arguments"]) == {"nm_id": 1}
    # a call without an id gets one, and its answer is matched to it
    assert msgs[5]["tool_call_id"] == msgs[4]["tool_calls"][0]["id"]
    assert json.loads(msgs[5]["content"]) == {"accepted": False}


def test_turn_is_parsed_into_function_calls():
    server = Server(reply(("get_product_card", {"nm_id": 100101}), ("search_shop_policy", "not json")))
    turn = client(server).generate(
        system="s", contents=[{"role": "user", "parts": [{"text": "x"}]}], tools=TOOLS
    )
    assert [c.name for c in turn.calls] == ["get_product_card", "search_shop_policy"]
    assert turn.calls[0].args == {"nm_id": 100101} and turn.calls[1].args == {}
    assert (turn.input_tokens, turn.output_tokens, turn.model) == (120, 30, "qwen3.5:9b")
    body = server.bodies[0]
    assert body["model"] == "qwen3.5:9b" and body["tool_choice"] == "required"
    assert body["messages"][0] == {"role": "system", "content": "s"}
    assert "reasoning_effort" not in body


def test_reasoning_effort_and_key_are_sent():
    server = Server(reply(("submit_decision", GOOD)))
    seen = {}

    def spy(request):
        seen["auth"] = request.headers.get("authorization")
        return server(request)

    c = OpenAICompatClient(transport=httpx.MockTransport(spy), reasoning_effort="none", api_key="k")
    c.generate(system="s", contents=[], tools=TOOLS)
    assert server.bodies[0]["reasoning_effort"] == "none" and seen["auth"] == "Bearer k"


def test_server_errors_are_retried_then_reported():
    server = Server(500, 503, reply(("submit_decision", GOOD)))
    turn = client(server).generate(system="s", contents=[], tools=TOOLS)
    assert turn.attempts == 3
    with pytest.raises(LlmError) as e:
        client(Server(500, 500, 500)).generate(system="s", contents=[], tools=TOOLS)
    assert e.value.kind == "unavailable"
    with pytest.raises(LlmError) as e:
        client(Server(400)).generate(system="s", contents=[], tools=TOOLS)
    assert e.value.kind == "bad_request"


def test_unreachable_server_is_unavailable():
    def down(request):
        raise httpx.ConnectError("refused")

    c = OpenAICompatClient(transport=httpx.MockTransport(down), sleep=lambda s: None)
    with pytest.raises(LlmError) as e:
        c.generate(system="s", contents=[], tools=TOOLS)
    assert e.value.kind == "unavailable"


def test_agent_runs_on_the_local_client():
    server = Server(
        reply(("get_product_card", {"nm_id": 100101})),
        reply(("submit_decision", {**GOOD, "reply": "Вернём деньги!"})),
        reply(("submit_decision", GOOD)),
    )
    res = ReviewAgent(client(server)).run(Review(text="Маломерит", nm_id=100101))
    assert res.error is None and not res.blocked and res.guard_retries == 1
    assert res.decision.reply == GOOD["reply"]
    # the card went back as a tool message with the call id; the rejection too
    assert server.bodies[1]["messages"][-1]["role"] == "tool"
    assert server.bodies[1]["messages"][-1]["tool_call_id"] == "call_0"
    assert json.loads(server.bodies[2]["messages"][-1]["content"])["accepted"] is False


def test_settings_pick_the_local_client(monkeypatch):
    for k, v in {
        "LLM_PROVIDER": "openai",
        "OPENAI_MODEL": "qwen3:8b",
        "OPENAI_REASONING_EFFORT": "none",
    }.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    s = config.load()
    assert config.llm_configured(s) and config.model_name(s) == "qwen3:8b"
    llm = config.make_llm(s)
    assert isinstance(llm, OpenAICompatClient) and llm.reasoning_effort == "none"
