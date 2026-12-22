"""Settings from the environment (and .env for local runs)."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    fallback_models: list[str] = field(default_factory=list)
    wb_token: str | None = None
    ozon_client_id: str | None = None
    ozon_api_key: str | None = None
    # Replies are posted to a marketplace only with MP_PUBLISH=1; otherwise every run is a dry run.
    publish: bool = False
    # Requests per minute per client IP for the public demo page.
    demo_rpm: int = 5


def load() -> Settings:
    load_dotenv()

    def opt(name: str) -> str | None:
        return os.environ.get(name, "").strip() or None

    return Settings(
        gemini_api_key=opt("GEMINI_API_KEY"),
        gemini_model=opt("GEMINI_MODEL") or "gemini-3.5-flash-lite",
        fallback_models=[m.strip() for m in (opt("GEMINI_FALLBACK_MODELS") or "").split(",") if m.strip()],
        wb_token=opt("WB_TOKEN"),
        ozon_client_id=opt("OZON_CLIENT_ID"),
        ozon_api_key=opt("OZON_API_KEY"),
        publish=opt("MP_PUBLISH") == "1",
        demo_rpm=int(opt("DEMO_RPM") or 5),
    )


def make_llm(s: Settings):
    from .llm import GeminiClient

    if not s.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY не задан")
    return GeminiClient(api_key=s.gemini_api_key, model=s.gemini_model, fallback_models=s.fallback_models)
