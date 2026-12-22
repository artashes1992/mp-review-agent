"""Minimal Gemini API client for function calling (REST generateContent, no SDK).

Retries on 429/5xx/network errors, then moves to the next model in the fallback list: on the free
tier a model may answer 503 when overloaded or 429 when its quota is used up.
"""

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class LlmError(Exception):
    def __init__(self, message: str, kind: str) -> None:
        super().__init__(message)
        self.kind = kind  # rate_limit | unavailable | bad_request | blocked


@dataclass
class FunctionCall:
    name: str
    args: dict[str, Any]
    id: str | None = None


@dataclass
class LlmTurn:
    content: dict[str, Any]  # the model's message, appended to the history as is (keeps thought signatures)
    calls: list[FunctionCall]
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0  # answer and thinking tokens
    attempts: int = 1
    finish_reason: str | None = None


@dataclass
class GeminiClient:
    api_key: str
    model: str = "gemini-3.5-flash-lite"
    fallback_models: list[str] = field(default_factory=list)
    timeout: float = 60.0
    max_retries: int = 2
    thinking_level: str | None = "low"
    transport: httpx.BaseTransport | None = None
    sleep: Callable[[float], None] = time.sleep

    def __post_init__(self) -> None:
        self._http = httpx.Client(timeout=self.timeout, transport=self.transport)

    def generate(
        self,
        *,
        system: str,
        contents: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        allowed: list[str] | None = None,
    ) -> LlmTurn:
        """One model turn. The model must call one of `tools` (mode ANY); `allowed` narrows the choice."""
        calling: dict[str, Any] = {"mode": "ANY"}
        if allowed:
            calling["allowedFunctionNames"] = allowed
        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": contents,
            "tools": [{"functionDeclarations": tools}],
            "toolConfig": {"functionCallingConfig": calling},
            "generationConfig": {},
        }
        if self.thinking_level and self.model.startswith("gemini-3"):
            body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        last: LlmError | None = None
        attempts = 0
        for model in [self.model, *self.fallback_models]:
            for retry in range(self.max_retries + 1):
                attempts += 1
                try:
                    turn = self._call(model, body)
                    turn.attempts = attempts
                    return turn
                except _Retry as r:
                    last = LlmError(r.message, r.kind)
                    if r.kind == "rate_limit" and r.daily:
                        break  # this model's daily quota is gone: next model
                    if retry < self.max_retries:
                        self.sleep(r.delay * (retry + 1))
        assert last is not None
        raise last

    def _call(self, model: str, body: dict[str, Any]) -> LlmTurn:
        try:
            resp = self._http.post(
                API.format(model=model), json=body, headers={"x-goog-api-key": self.api_key}
            )
        except httpx.HTTPError as e:
            raise _Retry("unavailable", f"сеть: {type(e).__name__}", 2.0) from e
        if resp.status_code == 429:
            msg = _error_message(resp)
            raise _Retry("rate_limit", msg, _retry_delay(resp) or 5.0, daily="PerDay" in resp.text)
        if resp.status_code >= 500:
            raise _Retry("unavailable", f"HTTP {resp.status_code}", 3.0)
        if resp.status_code >= 400:
            raise LlmError(f"HTTP {resp.status_code}: {_error_message(resp)}", "bad_request")
        data = resp.json()
        cands = data.get("candidates") or []
        if not cands:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "нет ответа")
            raise LlmError(f"модель не ответила: {reason}", "blocked")
        cand = cands[0]
        content = cand.get("content") or {"role": "model", "parts": []}
        content.setdefault("role", "model")
        parts = content.get("parts") or []
        calls = [
            FunctionCall(
                p["functionCall"]["name"], p["functionCall"].get("args") or {}, p["functionCall"].get("id")
            )
            for p in parts
            if "functionCall" in p
        ]
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        usage = data.get("usageMetadata") or {}
        out_tokens = (usage.get("candidatesTokenCount") or 0) + (usage.get("thoughtsTokenCount") or 0)
        if not calls and cand.get("finishReason") == "MALFORMED_FUNCTION_CALL":
            raise _Retry("unavailable", "MALFORMED_FUNCTION_CALL", 0.5)
        return LlmTurn(
            content=content,
            calls=calls,
            text=text,
            model=data.get("modelVersion") or model,
            input_tokens=usage.get("promptTokenCount") or 0,
            output_tokens=out_tokens,
            finish_reason=cand.get("finishReason"),
        )


class _Retry(Exception):
    def __init__(self, kind: str, message: str, delay: float, daily: bool = False) -> None:
        super().__init__(message)
        self.kind, self.message, self.delay, self.daily = kind, message, delay, daily


def _error_message(resp: httpx.Response) -> str:
    try:
        return str(resp.json().get("error", {}).get("message", ""))[:300]
    except (json.JSONDecodeError, AttributeError):
        return resp.text[:300]


def _retry_delay(resp: httpx.Response) -> float | None:
    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', resp.text)
    return min(float(m.group(1)), 60.0) if m else None
