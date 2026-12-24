"""Settings from the environment (and .env for local runs)."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

from .llm_openai import DEFAULT_BASE_URL, DEFAULT_MODEL


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    fallback_models: list[str] = field(default_factory=list)
    # gemini | openai (any OpenAI-compatible server: Ollama, vLLM, llama.cpp, LM Studio)
    llm_provider: str = "gemini"
    openai_base_url: str = DEFAULT_BASE_URL
    openai_model: str = DEFAULT_MODEL
    openai_api_key: str | None = None
    openai_reasoning_effort: str | None = None
    # loop = the hand-written tool loop (agent.py); graph = the same steps as a LangGraph graph (graph.py)
    engine: str = "loop"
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
        llm_provider=(opt("LLM_PROVIDER") or "gemini").lower(),
        openai_base_url=opt("OPENAI_BASE_URL") or DEFAULT_BASE_URL,
        openai_model=opt("OPENAI_MODEL") or DEFAULT_MODEL,
        openai_api_key=opt("OPENAI_API_KEY"),
        openai_reasoning_effort=opt("OPENAI_REASONING_EFFORT"),
        engine=(opt("AGENT_ENGINE") or "loop").lower(),
        wb_token=opt("WB_TOKEN"),
        ozon_client_id=opt("OZON_CLIENT_ID"),
        ozon_api_key=opt("OZON_API_KEY"),
        publish=opt("MP_PUBLISH") == "1",
        demo_rpm=int(opt("DEMO_RPM") or 5),
    )


def llm_configured(s: Settings) -> bool:
    return s.llm_provider == "openai" or bool(s.gemini_api_key)


def model_name(s: Settings) -> str:
    return s.openai_model if s.llm_provider == "openai" else s.gemini_model


def make_llm(s: Settings):
    if s.llm_provider == "openai":
        from .llm_openai import OpenAICompatClient

        return OpenAICompatClient(
            base_url=s.openai_base_url,
            model=s.openai_model,
            api_key=s.openai_api_key,
            reasoning_effort=s.openai_reasoning_effort,
        )
    if s.llm_provider != "gemini":
        raise RuntimeError(f"LLM_PROVIDER={s.llm_provider}: нужен gemini или openai")
    from .llm import GeminiClient

    if not s.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY не задан")
    return GeminiClient(api_key=s.gemini_api_key, model=s.gemini_model, fallback_models=s.fallback_models)


def make_agent(s: Settings, llm=None):
    """The agent for AGENT_ENGINE: both engines take a Review and return the same AgentResult."""
    llm = llm if llm is not None else make_llm(s)
    if s.engine == "graph":
        from .graph import GraphAgent

        return GraphAgent(llm)
    if s.engine != "loop":
        raise RuntimeError(f"AGENT_ENGINE={s.engine}: нужен loop или graph")
    from .agent import ReviewAgent

    return ReviewAgent(llm)
