"""The same agent on any OpenAI-compatible server: Ollama, vLLM, llama.cpp server, LM Studio.

The agent keeps its history in the Gemini format (contents with functionCall / functionResponse parts),
so this client converts it to chat messages on every call and returns the model turn in the same format.
Nothing else in the agent changes: the prompt, the tools, the guard and the eval are shared.

Two details come from local servers:
- Ollama ignores `tool_choice` (checked on 0.40: a forced function was skipped for another one).
  So when the agent allows only some tools (the last step allows only submit_decision), the other
  tools are left out of the request instead.
- A local model sometimes returns arguments that are not JSON. They become `{}`, the agent then
  rejects the call with a schema error and the model gets one more try, as with Gemini.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from .llm import FunctionCall, LlmError, LlmTurn

DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "qwen3.5:9b"


def to_json_schema(schema: Any) -> Any:
    """Gemini declares types in upper case (OBJECT, STRING); JSON Schema wants lower case."""
    if isinstance(schema, dict):
        out = {}
        for key, value in schema.items():
            if key == "type" and isinstance(value, str):
                out[key] = value.lower()
            else:
                out[key] = to_json_schema(value)
        return out
    if isinstance(schema, list):
        return [to_json_schema(v) for v in schema]
    return schema


def to_openai_tools(tools: list[dict[str, Any]], allowed: list[str] | None = None) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": to_json_schema(t.get("parameters") or {"type": "object", "properties": {}}),
            },
        }
        for t in tools
        if not allowed or t["name"] in allowed
    ]


def to_messages(system: str, contents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Gemini-format history → chat messages. Call ids are kept so that answers match their calls."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
    pending: list[str] = []  # ids of the last assistant turn's calls, in order, for answers without an id
    for item in contents:
        parts = item.get("parts") or []
        if item.get("role") == "model":
            text = "".join(p.get("text", "") for p in parts if "text" in p and not p.get("thought"))
            calls = []
            for n, p in enumerate(parts):
                if "functionCall" not in p:
                    continue
                fc = p["functionCall"]
                call_id = fc.get("id") or f"call_{len(messages)}_{n}"
                calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": fc["name"],
                            "arguments": json.dumps(fc.get("args") or {}, ensure_ascii=False),
                        },
                    }
                )
            msg: dict[str, Any] = {"role": "assistant", "content": text}
            if calls:
                msg["tool_calls"] = calls
            pending = [c["id"] for c in calls]
            messages.append(msg)
            continue
        texts = []
        for p in parts:
            if "functionResponse" in p:
                fr = p["functionResponse"]
                call_id = fr.get("id") or (pending.pop(0) if pending else "")
                if fr.get("id") and fr["id"] in pending:
                    pending.remove(fr["id"])
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(fr.get("response"), ensure_ascii=False),
                    }
                )
            elif "text" in p:
                texts.append(p["text"])
        if texts:
            messages.append({"role": "user", "content": "\n".join(texts)})
    return messages


@dataclass
class OpenAICompatClient:
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str | None = None
    # None = the server's default; "none" switches thinking off on Ollama, "low"/"medium"/"high" set it.
    reasoning_effort: str | None = None
    max_tokens: int = 4000
    timeout: float = 300.0
    max_retries: int = 2
    transport: httpx.BaseTransport | None = None
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        self._http = httpx.Client(timeout=self.timeout, transport=self.transport)

    def generate(
        self,
        *,
        system: str,
        contents: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        allowed: list[str] | None = None,
    ) -> LlmTurn:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": to_messages(system, contents),
            "tools": to_openai_tools(tools, allowed),
            "tool_choice": "required",
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        last: LlmError | None = None
        for attempt in range(1, self.max_retries + 2):
            try:
                resp = self._http.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
            except httpx.HTTPError as e:
                last = LlmError(f"сеть: {type(e).__name__}: {e}", "unavailable")
            else:
                if resp.status_code == 429:
                    last = LlmError(f"HTTP 429: {resp.text[:300]}", "rate_limit")
                elif resp.status_code >= 500:
                    last = LlmError(f"HTTP {resp.status_code}: {resp.text[:300]}", "unavailable")
                elif resp.status_code >= 400:
                    raise LlmError(f"HTTP {resp.status_code}: {resp.text[:300]}", "bad_request")
                else:
                    turn = self._parse(resp.json())
                    turn.attempts = attempt
                    return turn
            if attempt <= self.max_retries:
                self.sleep(2.0 * attempt)
        assert last is not None
        raise last

    def _parse(self, data: dict[str, Any]) -> LlmTurn:
        try:
            choice = data["choices"][0]
            message = choice["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise LlmError(f"неожиданный ответ сервера: {str(data)[:300]}", "bad_request") from e
        text = message.get("content") or ""
        parts: list[dict[str, Any]] = [{"text": text}] if text else []
        calls = []
        for n, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw = fn.get("arguments")
            try:
                args = json.loads(raw) if isinstance(raw, str) else (raw or {})
            except json.JSONDecodeError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            call = FunctionCall(fn.get("name") or "", args, tc.get("id") or f"call_{n}")
            calls.append(call)
            parts.append({"functionCall": {"name": call.name, "args": call.args, "id": call.id}})
        usage = data.get("usage") or {}
        return LlmTurn(
            content={"role": "model", "parts": parts},
            calls=calls,
            text=text,
            model=data.get("model") or self.model,
            input_tokens=usage.get("prompt_tokens") or 0,
            output_tokens=usage.get("completion_tokens") or 0,
            finish_reason=choice.get("finish_reason"),
        )
