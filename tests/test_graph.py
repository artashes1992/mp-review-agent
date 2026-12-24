"""The LangGraph engine: the same results as the loop, and the manager step that waits in SQLite."""

import pytest
from test_agent import REVIEW, FakeLlm, submit, turn

from mp_review_agent import config
from mp_review_agent.agent import Review, ReviewAgent
from mp_review_agent.graph import GraphAgent, open_queue
from mp_review_agent.llm import FunctionCall, LlmError

CARD = FunctionCall("get_product_card", {"nm_id": 100101}, id="a1")
POLICY = FunctionCall("search_shop_policy", {"query": "размер"}, id="a2")
BAD = submit(reply="Напишите нам в Telegram, вернём деньги.")
HUMAN = submit(needs_human=True, reason="Покупатель пишет о браке.", reply="Спасибо за отзыв! Нам жаль.")


# Each scenario: the model's turns (or an error), the step limit.
SCENARIOS = {
    "tool then accepted": ([turn(CARD), turn(submit())], 6),
    "two tools in one turn": ([turn(CARD, POLICY), turn(submit())], 6),
    "tool and submit in one turn": ([turn(CARD, submit())], 6),
    "retry after a broken reply": (
        [turn(submit(reply="Вернём деньги и дарим промокод.")), turn(submit())],
        6,
    ),
    "blocked after two broken replies": ([turn(BAD), turn(BAD)], 6),
    "schema error then fixed": ([turn(submit(sentiment="angry", needs_human="yes")), turn(submit())], 6),
    "last step forces submit": ([turn(CARD), turn(CARD), turn(submit())], 3),
    "no submit at all": ([turn(CARD), turn(CARD)], 2),
    "model error": ([LlmError("quota", "rate_limit")], 6),
}


def comparable(res) -> dict:
    d = res.as_dict()
    d.pop("latency_ms")
    for t in d["trace"]:
        t.pop("ms", None)
    return d


@pytest.mark.parametrize("name", SCENARIOS)
def test_graph_gives_the_same_result_as_the_loop(name):
    turns, max_steps = SCENARIOS[name]
    loop_llm, graph_llm = FakeLlm(*turns), FakeLlm(*turns)
    loop = ReviewAgent(loop_llm, max_steps=max_steps).run(REVIEW)
    graph = GraphAgent(graph_llm, max_steps=max_steps).run(REVIEW)
    assert comparable(graph) == comparable(loop)
    # the model saw the same history and the same tool restrictions
    assert graph_llm.requests == loop_llm.requests


def test_graph_without_manager_ends_after_a_draft_for_a_person():
    res = GraphAgent(FakeLlm(turn(HUMAN))).run(REVIEW)
    assert res.decision.needs_human and res.decision.reply.startswith("Спасибо")


def queue(tmp_path, *turns):
    return open_queue(FakeLlm(*turns), str(tmp_path / "queue.sqlite"))


def test_review_for_a_person_waits_for_the_manager(tmp_path):
    agent = queue(tmp_path, turn(HUMAN))
    res = agent.run(Review(text="Пришло с дыркой", nm_id=100101, id="r1"), meta={"marketplace": "wb"})
    assert res.decision.needs_human
    [waiting] = agent.pending()
    assert waiting["thread_id"] == "r1" and waiting["meta"] == {"marketplace": "wb"}
    assert (
        waiting["draft"] == "Спасибо за отзыв! Нам жаль." and waiting["reason"] == "Покупатель пишет о браке."
    )
    assert waiting["blocked"] is False

    out = agent.resolve("r1", "edit", reply="Спасибо! Напишите номер заказа в чат, разберёмся.", by="Анна")
    assert out["manager"]["action"] == "edit" and out["manager"]["by"] == "Анна"
    assert out["manager"]["reply"] == "Спасибо! Напишите номер заказа в чат, разберёмся."
    assert out["manager"]["warnings"] == []
    assert agent.pending() == []


def test_the_queue_survives_a_restart(tmp_path):
    first = queue(tmp_path, turn(HUMAN))
    first.run(Review(text="Пришло с дыркой", nm_id=100101, id="r2"))
    # another process opens the same file: the review still waits, the model is not called again
    second = queue(tmp_path)
    assert [w["thread_id"] for w in second.pending()] == ["r2"]
    out = second.resolve("r2", "approve")
    assert out["manager"]["reply"] == "Спасибо за отзыв! Нам жаль."


def test_blocked_draft_is_shown_with_its_problems_and_can_be_rejected(tmp_path):
    agent = queue(tmp_path, turn(BAD), turn(BAD))
    res = agent.run(Review(text="Маломерит", nm_id=100101, id="r3"))
    assert res.blocked
    [waiting] = agent.pending()
    assert waiting["blocked"] is True
    assert {v["code"] for v in waiting["violations"]} == {"contact", "promise"}
    out = agent.resolve("r3", "reject")
    assert out["manager"]["action"] == "reject" and out["manager"]["reply"] is None


def test_manager_approving_a_broken_draft_gets_warnings(tmp_path):
    agent = queue(tmp_path, turn(BAD), turn(BAD))
    agent.run(Review(text="Маломерит", nm_id=100101, id="r4"))
    out = agent.resolve("r4", "approve")
    assert {w["code"] for w in out["manager"]["warnings"]} == {"contact", "promise"}


def test_accepted_reply_does_not_wait(tmp_path):
    agent = queue(tmp_path, turn(submit()))
    res = agent.run(Review(text="Маломерит", nm_id=100101, id="r5"))
    assert not res.decision.needs_human and agent.pending() == []


def test_resolve_checks_the_thread_and_the_action(tmp_path):
    agent = queue(tmp_path, turn(HUMAN))
    with pytest.raises(KeyError):
        agent.resolve("nope", "approve")
    agent.run(Review(text="Пришло с дыркой", nm_id=100101, id="r6"))
    with pytest.raises(ValueError):
        agent.resolve("r6", "edit", reply="  ")
    assert [w["thread_id"] for w in agent.pending()] == ["r6"]


def test_manager_step_needs_a_checkpointer():
    with pytest.raises(ValueError):
        GraphAgent(FakeLlm(), hitl=True)


def test_engine_is_chosen_by_settings():
    llm = FakeLlm()
    assert isinstance(config.make_agent(config.Settings(), llm=llm), ReviewAgent)
    assert isinstance(config.make_agent(config.Settings(engine="graph"), llm=llm), GraphAgent)
    with pytest.raises(RuntimeError):
        config.make_agent(config.Settings(engine="crew"), llm=llm)
