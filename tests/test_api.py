from fastapi.testclient import TestClient

from mp_review_agent import api
from mp_review_agent.agent import AgentResult, Decision


class FakeAgent:
    def __init__(self):
        self.seen = []

    def run(self, review):
        self.seen.append(review)
        return AgentResult(
            decision=Decision("neutral", ["size"], False, "размер", "Спасибо за отзыв!"), steps=2
        )


def make_client(agent):
    api.app.dependency_overrides[api.get_agent] = lambda: agent
    api.limiter = api.RateLimiter(per_minute=2, per_day=100)
    return TestClient(api.app)


def test_page_and_catalog():
    c = TestClient(api.app)
    assert "Агент ответов на отзывы" in c.get("/").text
    assert c.get("/api/health").json()["status"] == "ok"
    assert len(c.get("/api/products").json()) == 23
    assert c.get("/api/products/100101").json()["name"].startswith("Платье")
    assert c.get("/api/products/1").status_code == 404
    examples = c.get("/api/examples").json()
    assert examples and all({"title", "text", "nm_id"} <= set(e) for e in examples)


def test_review_endpoint_and_rate_limit():
    agent = FakeAgent()
    c = make_client(agent)
    body = {"text": "Платье маломерит", "nm_id": 100101, "rating": 3}
    r = c.post("/api/review", json=body)
    assert r.status_code == 200
    assert r.json()["decision"]["topics"] == ["size"]
    assert agent.seen[0].nm_id == 100101 and agent.seen[0].rating == 3
    assert c.post("/api/review", json=body).status_code == 200
    assert c.post("/api/review", json=body).status_code == 429  # 2 per minute in this test
    api.app.dependency_overrides.clear()


def test_review_validation():
    c = make_client(FakeAgent())
    assert c.post("/api/review", json={"text": ""}).status_code == 422
    assert c.post("/api/review", json={"text": "ок" * 1500}).status_code == 422
    assert c.post("/api/review", json={"text": "Норм", "rating": 9}).status_code == 422
    api.app.dependency_overrides.clear()


def test_rate_limiter_window():
    now = [0.0]
    lim = api.RateLimiter(per_minute=1, per_day=2, clock=lambda: now[0])
    assert lim.allow("a") and not lim.allow("a")
    now[0] = 61
    assert lim.allow("a")
    assert not lim.allow("b")  # the daily cap of 2 is used up


def test_client_ip_trusts_header_only_behind_proxy(monkeypatch):
    from starlette.requests import Request

    req = Request({"type": "http", "headers": [(b"x-real-ip", b"203.0.113.7")], "client": ("10.0.0.2", 5000)})
    monkeypatch.setattr(api, "TRUST_PROXY", False)
    assert api.client_ip(req) == "10.0.0.2"
    monkeypatch.setattr(api, "TRUST_PROXY", True)
    assert api.client_ip(req) == "203.0.113.7"


def test_review_with_an_outside_card():
    agent = FakeAgent()
    c = make_client(agent)
    card = {"nm_id": 555, "name": "Платье миди", "size_chart": [{"размер": "M"}], "extra": "x"}
    body = {"text": "Маломерит в груди", "nm_id": 555, "rating": 3, "card": card}
    assert c.post("/api/review", json=body).status_code == 200
    assert agent.seen[0].card == {"nm_id": 555, "name": "Платье миди", "size_chart": [{"размер": "M"}]}
    # a card for another article is not used
    assert c.post("/api/review", json={**body, "nm_id": 556}).status_code == 200
    assert agent.seen[1].card is None
    big = {**card, "description": "д" * 13000}
    assert c.post("/api/review", json={**body, "card": big}).status_code == 422
    api.app.dependency_overrides.clear()


WB_BODY = {
    "card": {"nm_id": 555, "imt_id": 1, "imt_name": "Платье миди"},
    "feedbacks": {
        "feedbackCount": 1,
        "feedbacks": [
            {
                "id": "a",
                "nmId": 555,
                "text": "Маломерит",
                "productValuation": 2,
                "matchingSize": "smaller",
                "createdDate": "2026-12-01T10:00:00Z",
                "answer": None,
            }
        ],
    },
}


def test_wb_digest_without_model_and_rate_limit():
    api.app.dependency_overrides[api.get_digest_llm] = lambda: None
    api.wb_limiter = api.RateLimiter(per_minute=1, per_day=10)
    c = TestClient(api.app)
    r = c.post("/api/wb/digest", json=WB_BODY)
    assert r.status_code == 200
    d = r.json()
    assert d["product"]["name"] == "Платье миди" and d["labels"]["error"] == "модель не настроена"
    assert d["answers"]["unanswered_negative"] == 1 and d["negative"][0]["text"] == "Маломерит"
    assert c.post("/api/wb/digest", json=WB_BODY).status_code == 429
    api.app.dependency_overrides.clear()


def test_wb_digest_validation():
    api.wb_limiter = api.RateLimiter(per_minute=10, per_day=10)
    c = TestClient(api.app)
    assert c.post("/api/wb/digest", json={**WB_BODY, "card": {"imt_id": 1}}).status_code == 422
    many = {"feedbacks": [{}] * (api.MAX_FEEDBACKS + 1)}
    assert c.post("/api/wb/digest", json={**WB_BODY, "feedbacks": many}).status_code == 422
