"""HTTP API and the demo page."""

import json
import os
import threading
import time
from collections import deque
from importlib import resources
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator

from . import __version__, catalog, config, digest, wb_public
from .agent import Llm, Review

settings = config.load()
app = FastAPI(
    title="mp-review-agent",
    version=__version__,
    description=(
        "Разбор отзывов WB и Ozon и черновики ответов продавца: Gemini, вызов инструментов, проверка ответа."
    ),
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)


def _data(name: str) -> str:
    return resources.files("mp_review_agent").joinpath(name).read_text("utf-8")


class RateLimiter:
    """Per-IP requests per minute plus a daily cap for the whole instance (the demo spends a free quota)."""

    def __init__(self, per_minute: int, per_day: int, clock=time.monotonic) -> None:
        self.per_minute, self.per_day, self.clock = per_minute, per_day, clock
        self.hits: dict[str, deque[float]] = {}
        self.day: deque[float] = deque()
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = self.clock()
        with self.lock:
            while self.day and now - self.day[0] > 86400:
                self.day.popleft()
            q = self.hits.setdefault(key, deque())
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute or len(self.day) >= self.per_day:
                return False
            q.append(now)
            self.day.append(now)
            return True


limiter = RateLimiter(settings.demo_rpm, per_day=300)
# A WB digest sends up to 60 reviews to the model in one call, so it gets a lower limit of its own.
wb_limiter = RateLimiter(per_minute=3, per_day=150)
MAX_CARD_CHARS = 12000
MAX_FEEDBACKS = 1000


class ReviewIn(BaseModel):
    text: str = Field(min_length=3, max_length=2000, description="Текст отзыва")
    nm_id: int | None = Field(default=None, description="Артикул товара из демо-каталога")
    rating: int | None = Field(default=None, ge=1, le=5, description="Оценка, если есть")
    card: dict[str, Any] | None = Field(
        default=None, description="Карточка товара не из каталога: поле card из ответа /api/wb/digest"
    )

    @field_validator("card")
    @classmethod
    def small_card(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        if v is None:
            return None
        v = {k: v[k] for k in wb_public.CARD_KEYS if k in v}
        if len(json.dumps(v, ensure_ascii=False)) > MAX_CARD_CHARS:
            raise ValueError(f"карточка длиннее {MAX_CARD_CHARS} знаков")
        return v


class WbDigestIn(BaseModel):
    card: dict[str, Any] = Field(description="card.json товара с basket-NN.wbbasket.ru")
    feedbacks: dict[str, Any] = Field(description="Ответ feedbacks2.wb.ru/feedbacks/v2/{imt_id}")

    @field_validator("card")
    @classmethod
    def card_has_nm(cls, v: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(v.get("nm_id"), int):
            raise ValueError("в карточке нет nm_id")
        return v

    @field_validator("feedbacks")
    @classmethod
    def not_too_many(cls, v: dict[str, Any]) -> dict[str, Any]:
        items = v.get("feedbacks") or []
        if not isinstance(items, list) or len(items) > MAX_FEEDBACKS:
            raise ValueError(f"feedbacks — список не длиннее {MAX_FEEDBACKS}")
        return v


def get_agent() -> Any:
    """ReviewAgent or GraphAgent (AGENT_ENGINE): both take a Review and return an AgentResult."""
    if not config.llm_configured(settings):
        raise HTTPException(503, "Модель не настроена: нет GEMINI_API_KEY")
    return config.make_agent(settings)


def get_digest_llm() -> Llm | None:
    """Without a key the digest still returns the plain numbers, only the topic labels are missing."""
    return config.make_llm(settings) if config.llm_configured(settings) else None


# Vercel sets x-real-ip to the caller's address itself. Without such a proxy in front anyone can send that
# header, so it is trusted only on Vercel (VERCEL=1) or when TRUST_PROXY=1.
TRUST_PROXY = os.environ.get("VERCEL") == "1" or os.environ.get("TRUST_PROXY") == "1"


def client_ip(request: Request) -> str:
    if TRUST_PROXY and (ip := request.headers.get("x-real-ip")):
        return ip
    return request.client.host if request.client else "unknown"


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return _data("static/index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "model": config.model_name(settings),
        "engine": settings.engine,
        "llm_configured": config.llm_configured(settings),
    }


@app.get("/api/products")
def products() -> list[dict[str, Any]]:
    return catalog.products()


@app.get("/api/products/{nm_id}")
def product(nm_id: int) -> dict[str, Any]:
    card = catalog.get_card(nm_id)
    if card is None:
        raise HTTPException(404, "Нет такого товара")
    return card


@app.get("/api/examples")
def examples() -> list[dict[str, Any]]:
    return json.loads(_data("data/examples.json"))


@app.get("/api/eval")
def eval_summary() -> dict[str, Any]:
    try:
        return json.loads(_data("data/eval_summary.json"))
    except FileNotFoundError as e:
        raise HTTPException(404, "Отчёта ещё нет") from e


@app.post("/api/review")
def review(body: ReviewIn, request: Request, agent: Annotated[Any, Depends(get_agent)]) -> dict[str, Any]:
    if not limiter.allow(client_ip(request)):
        raise HTTPException(429, "Слишком много запросов. Попробуйте через минуту.")
    card = body.card if body.card and body.card.get("nm_id") == body.nm_id else None
    res = agent.run(Review(text=body.text.strip(), nm_id=body.nm_id, rating=body.rating, card=card))
    return res.as_dict()


@app.post("/api/wb/digest")
def wb_digest(
    body: WbDigestIn, request: Request, llm: Annotated[Llm | None, Depends(get_digest_llm)]
) -> dict[str, Any]:
    """Digest of a WB card's reviews. The page loads the card and the reviews from WB in the browser."""
    if not wb_limiter.allow(client_ip(request)):
        raise HTTPException(429, "Слишком много запросов. Попробуйте через минуту.")
    return digest.build(body.card, body.feedbacks, llm)
