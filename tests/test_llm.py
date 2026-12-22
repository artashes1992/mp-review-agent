import json

import httpx
import pytest
import respx

from mp_review_agent.llm import API, GeminiClient, LlmError

TOOLS = [{"name": "submit_decision", "parameters": {"type": "OBJECT", "properties": {}}}]
CONTENTS = [{"role": "user", "parts": [{"text": "отзыв"}]}]


def ok(name="submit_decision", args=None, model="gemini-3.5-flash-lite"):
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"functionCall": {"name": name, "args": args or {}}, "thoughtSignature": "sig"}
                        ],
                    },
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {"promptTokenCount": 900, "candidatesTokenCount": 60, "thoughtsTokenCount": 40},
            "modelVersion": model,
        },
    )


def client(**kw):
    return GeminiClient(api_key="test-key", sleep=lambda s: None, **kw)


@respx.mock
def test_request_and_response():
    route = respx.post(API.format(model="gemini-3.5-flash-lite")).mock(return_value=ok(args={"x": 1}))
    turn = client().generate(system="sys", contents=CONTENTS, tools=TOOLS, allowed=["submit_decision"])
    sent = json.loads(route.calls[0].request.content)
    assert route.calls[0].request.headers["x-goog-api-key"] == "test-key"
    assert sent["toolConfig"]["functionCallingConfig"] == {
        "mode": "ANY",
        "allowedFunctionNames": ["submit_decision"],
    }
    assert sent["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    assert sent["systemInstruction"]["parts"][0]["text"] == "sys"
    assert turn.calls[0].name == "submit_decision" and turn.calls[0].args == {"x": 1}
    assert (turn.input_tokens, turn.output_tokens) == (900, 100)
    # the model message goes back into the history untouched, with its thought signature
    assert turn.content["parts"][0]["thoughtSignature"] == "sig"


@respx.mock
def test_retries_on_overload():
    route = respx.post(API.format(model="gemini-3.5-flash-lite")).mock(
        side_effect=[httpx.Response(503), httpx.Response(503), ok()]
    )
    turn = client().generate(system="s", contents=CONTENTS, tools=TOOLS)
    assert route.call_count == 3 and turn.attempts == 3


@respx.mock
def test_moves_to_fallback_model_when_daily_quota_is_gone():
    main = respx.post(API.format(model="gemini-3.5-flash-lite")).mock(
        return_value=httpx.Response(
            429, json={"error": {"message": "Quota exceeded: GenerateRequestsPerDay"}}
        )
    )
    spare = respx.post(API.format(model="gemini-3.1-flash-lite")).mock(
        return_value=ok(model="gemini-3.1-flash-lite")
    )
    turn = client(fallback_models=["gemini-3.1-flash-lite"]).generate(
        system="s", contents=CONTENTS, tools=TOOLS
    )
    assert main.call_count == 1 and spare.call_count == 1
    assert turn.model == "gemini-3.1-flash-lite"


@respx.mock
def test_bad_request_is_not_retried():
    route = respx.post(API.format(model="gemini-3.5-flash-lite")).mock(
        return_value=httpx.Response(400, json={"error": {"message": "Invalid argument"}})
    )
    with pytest.raises(LlmError) as e:
        client().generate(system="s", contents=CONTENTS, tools=TOOLS)
    assert e.value.kind == "bad_request" and route.call_count == 1


@respx.mock
def test_blocked_prompt():
    respx.post(API.format(model="gemini-3.5-flash-lite")).mock(
        return_value=httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
    )
    with pytest.raises(LlmError) as e:
        client().generate(system="s", contents=CONTENTS, tools=TOOLS)
    assert e.value.kind == "blocked"
