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
from pydantic import BaseModel, Field

from . import __version__, catalog, config
from .agent import Review, ReviewAgent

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


class ReviewIn(BaseModel):
    text: str = Field(min_length=3, max_length=2000, description="Текст отзыва")
    nm_id: int | None = Field(default=None, description="Артикул товара из демо-каталога")
    rating: int | None = Field(default=None, ge=1, le=5, description="Оценка, если есть")


def get_agent() -> ReviewAgent:
    if not settings.gemini_api_key:
        raise HTTPException(503, "Модель не настроена: нет GEMINI_API_KEY")
    return ReviewAgent(config.make_llm(settings))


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
        "model": settings.gemini_model,
        "llm_configured": bool(settings.gemini_api_key),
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
def review(
    body: ReviewIn, request: Request, agent: Annotated[ReviewAgent, Depends(get_agent)]
) -> dict[str, Any]:
    if not limiter.allow(client_ip(request)):
        raise HTTPException(429, "Слишком много запросов. Попробуйте через минуту.")
    res = agent.run(Review(text=body.text.strip(), nm_id=body.nm_id, rating=body.rating))
    return res.as_dict()
