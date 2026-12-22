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
