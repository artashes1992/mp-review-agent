import json

import httpx
import respx

from mp_review_agent.agent import AgentResult, Decision
from mp_review_agent.marketplaces import MpReview, OzonClient, WbClient
from mp_review_agent.sync import sync

WB = "https://feedbacks-api.wildberries.ru"
OZON = "https://api-seller.ozon.ru"


@respx.mock
def test_wb_list_and_answer():
    listing = respx.get(f"{WB}/api/v1/feedbacks").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": {
                    "countUnanswered": 1,
                    "feedbacks": [
                        {
                            "id": "YX52RZ",
                            "text": "Село хорошо",
                            "pros": "Ткань",
                            "cons": "",
                            "productValuation": 4,
                            "createdDate": "2026-12-20T10:20:48+03:00",
                            "productDetails": {"nmId": 100101, "productName": "Платье"},
                        }
                    ],
                },
                "error": False,
            },
        )
    )
    answer = respx.post(f"{WB}/api/v1/feedbacks/answer").mock(return_value=httpx.Response(204))
    wb = WbClient("token-1")
    [r] = wb.unanswered(limit=10)
    q = listing.calls[0].request.url.params
    assert (q["isAnswered"], q["take"], q["skip"]) == ("false", "10", "0")
    assert listing.calls[0].request.headers["Authorization"] == "token-1"
    assert r.text == "Село хорошо\nДостоинства: Ткань"
    assert (r.id, r.rating, r.product_id) == ("YX52RZ", 4, 100101)
    wb.answer("YX52RZ", "Спасибо за отзыв!")
    assert json.loads(answer.calls[0].request.content) == {"id": "YX52RZ", "text": "Спасибо за отзыв!"}


@respx.mock
def test_ozon_list_and_comment():
    listing = respx.post(f"{OZON}/v1/review/list").mock(
        return_value=httpx.Response(
            200,
            json={
                "reviews": [
                    {"id": "r-1", "sku": 555, "text": "Маломерит", "rating": 3, "status": "UNPROCESSED"}
                ]
            },
        )
    )
    create = respx.post(f"{OZON}/v1/review/comment/create").mock(
        return_value=httpx.Response(200, json={"comment_id": "c-9"})
    )
    oz = OzonClient("123", "key")
    [r] = oz.unanswered(limit=5)
    sent = json.loads(listing.calls[0].request.content)
    assert sent == {"limit": 20, "sort_dir": "DESC", "status": "UNPROCESSED"}  # Ozon accepts 20..100
    assert listing.calls[0].request.headers["Client-Id"] == "123"
    assert (r.id, r.product_id, r.rating) == ("r-1", 555, 3)
    oz.answer("r-1", "Спасибо!")
    assert json.loads(create.calls[0].request.content) == {
        "review_id": "r-1",
        "text": "Спасибо!",
        "mark_review_as_processed": True,
    }


class Source:
    def __init__(self, reviews):
        self.reviews, self.posted = reviews, []

    def unanswered(self, limit=50):
        return self.reviews[:limit]

    def answer(self, review_id, text):
        self.posted.append((review_id, text))


class ScriptedAgent:
    """Returns a fixed result per review id."""

    def __init__(self, results):
        self.results = results

    def run(self, review):
        return self.results[review.id]


def result(needs_human=False, blocked=False, error=None):
    d = None if error else Decision("positive", [], needs_human, "причина", "Спасибо за отзыв!")
    return AgentResult(decision=d, blocked=blocked, error=error)


REVIEWS = [MpReview("wb", i, "текст") for i in ("ok", "human", "blocked", "err")] + [
    MpReview("wb", "empty", " ")
]
RESULTS = {
    "ok": result(),
    "human": result(needs_human=True),
    "blocked": result(needs_human=True, blocked=True),
    "err": result(error="rate_limit: quota"),
}


def test_dry_run_posts_nothing():
    src = Source(REVIEWS)
    items = sync(src, ScriptedAgent(RESULTS), publish=False)
    assert [i.action for i in items] == ["dry_run", "manager", "manager", "error", "skipped"]
    assert src.posted == []


def test_publish_posts_only_clean_replies_that_need_no_manager():
    src = Source(REVIEWS)
    items = sync(src, ScriptedAgent(RESULTS), publish=True)
    assert [i.action for i in items] == ["published", "manager", "manager", "error", "skipped"]
    assert src.posted == [("ok", "Спасибо за отзыв!")]
