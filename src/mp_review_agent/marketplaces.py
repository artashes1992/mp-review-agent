"""Wildberries and Ozon review APIs: fetch unanswered reviews, post a seller reply.

Wildberries: Feedbacks API, `Authorization: <token>` header (spec: dev.wildberries.ru, "Отзывы").
Ozon: Seller API review methods, `Client-Id` and `Api-Key` headers; they need the Premium Plus plan.
"""

from dataclasses import dataclass
from typing import Any

import httpx


class MarketplaceError(Exception):
    pass


@dataclass
class MpReview:
    marketplace: str  # wb | ozon
    id: str
    text: str
    rating: int | None = None
    product_id: int | None = None  # WB nmId or Ozon SKU
    product_name: str | None = None
    created_at: str | None = None


class WbClient:
    BASE = "https://feedbacks-api.wildberries.ru"
    SANDBOX = "https://feedbacks-api-sandbox.wildberries.ru"

    def __init__(
        self, token: str, sandbox: bool = False, transport: httpx.BaseTransport | None = None
    ) -> None:
        self.http = httpx.Client(
            base_url=self.SANDBOX if sandbox else self.BASE,
            headers={"Authorization": token},
            timeout=30,
            transport=transport,
        )

    def unanswered(self, limit: int = 50) -> list[MpReview]:
        params = {"isAnswered": "false", "take": limit, "skip": 0, "order": "dateDesc"}
        data = _json(self.http.get("/api/v1/feedbacks", params=params))
        if data.get("error"):
            raise MarketplaceError(f"WB: {data.get('errorText')}")
        out = []
        for f in (data.get("data") or {}).get("feedbacks") or []:
            details = f.get("productDetails") or {}
            out.append(
                MpReview(
                    marketplace="wb",
                    id=f["id"],
                    text=_join(f.get("text"), ("Достоинства", f.get("pros")), ("Недостатки", f.get("cons"))),
                    rating=f.get("productValuation"),
                    product_id=details.get("nmId"),
                    product_name=details.get("productName"),
                    created_at=f.get("createdDate"),
                )
            )
        return out

    def answer(self, review_id: str, text: str) -> None:
        resp = self.http.post("/api/v1/feedbacks/answer", json={"id": review_id, "text": text})
        if resp.status_code != 204:
            raise MarketplaceError(f"WB: HTTP {resp.status_code} {resp.text[:200]}")


class OzonClient:
    BASE = "https://api-seller.ozon.ru"

    def __init__(self, client_id: str, api_key: str, transport: httpx.BaseTransport | None = None) -> None:
        self.http = httpx.Client(
            base_url=self.BASE,
            headers={"Client-Id": client_id, "Api-Key": api_key},
            timeout=30,
            transport=transport,
        )

    def unanswered(self, limit: int = 50) -> list[MpReview]:
        body = {"limit": max(20, min(100, limit)), "sort_dir": "DESC", "status": "UNPROCESSED"}
        data = _json(self.http.post("/v1/review/list", json=body))
        out = [
            MpReview(
                marketplace="ozon",
                id=r["id"],
                text=r.get("text") or "",
                rating=r.get("rating"),
                product_id=r.get("sku"),
                created_at=r.get("published_at"),
            )
            for r in data.get("reviews") or []
        ]
        return out[:limit]

    def answer(self, review_id: str, text: str) -> None:
        body = {"review_id": review_id, "text": text, "mark_review_as_processed": True}
        data = _json(self.http.post("/v1/review/comment/create", json=body))
        if not data.get("comment_id"):
            raise MarketplaceError(f"Ozon: нет comment_id в ответе: {str(data)[:200]}")


def _json(resp: httpx.Response) -> dict[str, Any]:
    if resp.status_code >= 400:
        raise MarketplaceError(f"HTTP {resp.status_code}: {resp.text[:300]}")
    return resp.json()


def _join(text: str | None, *labelled: tuple[str, str | None]) -> str:
    parts = [text.strip()] if text and text.strip() else []
    parts += [f"{label}: {value.strip()}" for label, value in labelled if value and value.strip()]
    return "\n".join(parts)
