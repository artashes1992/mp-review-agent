from datetime import UTC, datetime, timedelta

from test_agent import FakeLlm, turn

from mp_review_agent import digest
from mp_review_agent.llm import FunctionCall, LlmError

NM, OTHER = 100, 200
CARD = {
    "nm_id": NM,
    "imt_id": 1,
    "imt_name": "Платье миди",
    "subj_name": "Платья",
    "nm_colors_names": "синий",
}


def review(i, text, rating=5, nm=NM, fit="", answered=True, size="M", color="синий"):
    day = f"2026-11-{30 - i:02d}T10:00:00Z"
    return {
        "id": f"f{i}",
        "nmId": nm,
        "text": text,
        "pros": "",
        "cons": "",
        "productValuation": rating,
        "size": size,
        "color": color,
        "matchingSize": fit,
        "createdDate": day,
        "answer": {"text": "ответ", "createDate": day.replace("T10", "T22")} if answered else None,
    }


def feedbacks():
    items = [
        review(1, "Маломерит в груди, обменяла", rating=3, answered=False, fit="smaller"),
        review(2, "В груди узко, а по длине хорошо", rating=4, fit="smaller"),
        review(3, "Тесновато в груди", rating=4, fit="smaller", size="L"),
        review(4, "Шов разошёлся после первой носки", rating=2, answered=False),
        review(5, "Отличное платье, ткань приятная", fit="ok"),
        review(6, "Всё хорошо", fit="ok"),
        review(7, "Цвет темнее, чем на фото", rating=3, nm=OTHER, color="зелёный", fit="bigger"),
        review(8, "Велико, большемерит", rating=4, nm=OTHER, color="зелёный", fit="bigger"),
        review(9, "Большемерит на размер", nm=OTHER, color="зелёный", fit="bigger"),
        review(10, "", nm=OTHER, color="зелёный", fit="ok"),
        review(11, "Сидит отлично", nm=OTHER, color="зелёный", fit="ok"),
        review(12, "Всё супер", nm=OTHER, color="зелёный", fit="ok"),
    ]
    return {
        "valuation": "4.6",
        "valuationDistribution": {"1": 0, "2": 1, "3": 2, "4": 3, "5": 6},
        "matchingSizePercentages": {"ok": 60, "smaller": 25, "bigger": 15},
        "feedbackCount": 12,
        "feedbackCountWithText": 11,
        "feedbacks": items,
    }


def labels_call(labels):
    return turn(FunctionCall("submit_labels", {"labels": labels}))


def lab(i, complaints=(), praise=(), sentiment="negative"):
    return {"id": f"r{i}", "sentiment": sentiment, "complaints": list(complaints), "praise": list(praise)}


GOOD_LABELS = [
    lab(1, ["size"]),
    lab(2, ["size"], ["description"], "neutral"),
    lab(3, ["size"]),
    lab(4, ["defect", "defect", "bogus"]),
    lab(5, [], ["quality"], "positive"),
    {"id": "r5", "sentiment": "negative", "complaints": ["smell"], "praise": []},  # duplicate id: ignored
    lab(6, [], [], "positive"),
    lab(7, ["description"]),
    lab(8, ["size"]),
    lab(9, ["size"]),
    lab(99, ["smell"]),  # not in the request: ignored
]


def test_stats_without_model():
    d = digest.build(CARD, feedbacks(), None)
    assert d["product"]["name"] == "Платье миди"
    assert d["totals"] == {"reviews": 12, "with_text": 11, "loaded": 12, "articles": 2}
    assert d["rating"]["wb_rating"] == "4.6" and d["rating"]["count"] == 12
    assert list(d["rating"]["distribution"]) == [5, 4, 3, 2, 1]
    assert d["fit"]["percent"] == {"ok": 60, "smaller": 25, "bigger": 15}
    assert d["fit"]["smaller_sizes"] == [["M", 2], ["L", 1]]
    # the green article: 3 of 6 marks are "bigger", the card as a whole has 15%
    assert d["fit"]["colors"] == [
        {"nm": OTHER, "color": "зелёный", "kind": "bigger", "count": 3, "of": 6, "share": 50}
    ]
    assert d["answers"] == {
        "answered": 10,
        "of": 12,
        "within_day": 9,
        "window": 11,
        "window_from": "2026-11-18",
        "unanswered_negative": 2,
    }
    assert d["labels"]["error"] == "модель не настроена" and d["topics"] == []
    assert any("25% покупателей отметили «маломерит»" in h and "размер M" in h for h in d["hints"])
    assert any(h.startswith("Артикул 200 («зелёный»): «большемерит» — 3 из 6") for h in d["hints"])
    assert any("Без ответа продавца 2 отзыва на 1–3★" in h for h in d["hints"])


def test_labels_counts_quotes_and_hints():
    llm = FakeLlm(labels_call(GOOD_LABELS))
    d = digest.build(CARD, feedbacks(), llm)
    req = llm.requests[0]
    assert req["allowed"] == ["submit_labels"] and req["tools"] == [digest.LABEL_TOOL]
    prompt = req["contents"][0]["parts"][0]["text"]
    assert "id=r1 | 3★ | размер M | покупатель отметил: маломерит" in prompt
    assert prompt.count("id=r") == 11  # reviews without text are not sent

    assert d["labels"]["labeled"] == 9 and d["labels"]["of"] == 11 and d["labels"]["error"] is None
    by = {t["topic"]: t for t in d["topics"]}
    assert list(by) == ["size", "description", "defect", "quality"]  # most complaints, then most praise
    assert (by["size"]["complaints"], by["size"]["praise"]) == (5, 0)
    assert by["size"]["parts"] == [["грудь", 3], ["длина", 1]]
    assert by["defect"]["complaints"] == 1 and "smell" not in by  # duplicate and unknown ids ignored
    assert (by["description"]["complaints"], by["description"]["praise"]) == (1, 1)
    assert [q["text"] for q in by["size"]["quotes"]] == [
        "Маломерит в груди, обменяла",
        "В груди узко, а по длине хорошо",
    ]
    assert by["size"]["quotes"][0] == {
        "date": "2026-11-29",
        "rating": 3,
        "size": "M",
        "color": "синий",
        "text": "Маломерит в груди, обменяла",
    }
    size_hint = next(h for h in d["hints"] if h.startswith("О размере и посадке"))
    assert "5 из 9" in size_hint and "про грудь: 3 из 5" in size_hint
    # the newest 1–3★ reviews with text, with their labels
    assert [n["full_text"][:10] for n in d["negative"]] == ["Маломерит ", "Шов разошё", "Цвет темне"]
    assert d["negative"][1]["label"]["complaints"] == ["defect"] and d["negative"][1]["answered"] is False


def test_older_negative_reviews_are_labeled_but_not_counted():
    llm = FakeLlm(labels_call([lab(1, ["size"]), lab(2, ["size"]), lab(3, ["defect"]), lab(4, ["quality"])]))
    d = digest.build(CARD, feedbacks(), llm, limit=2)
    prompt = llm.requests[0]["contents"][0]["parts"][0]["text"]
    assert prompt.count("id=r") == 4  # 2 newest + 2 older negative ones
    assert d["labels"]["of"] == 2 and d["labels"]["labeled"] == 2
    assert [t["topic"] for t in d["topics"]] == ["size"]
    assert [n["label"]["complaints"] for n in d["negative"]] == [["size"], ["defect"], ["quality"]]


def test_model_error_keeps_the_numbers():
    d = digest.build(CARD, feedbacks(), FakeLlm(LlmError("quota", "rate_limit")))
    assert d["labels"]["error"] == "rate_limit: quota" and d["topics"] == []
    assert d["answers"]["answered"] == 10 and d["fit"]["colors"]


def test_no_reviews():
    d = digest.build(CARD, {"feedbacks": None, "feedbackCount": 0}, FakeLlm())
    assert d["totals"]["loaded"] == 0 and d["labels"]["error"] is None and d["hints"] == []
    assert d["rating"]["average"] is None and d["fit"]["percent"] is None


def test_plural():
    assert [digest.plural(n, "отзыв", "отзыва", "отзывов") for n in (1, 2, 5, 11, 21, 22, 112)] == [
        "отзыв",
        "отзыва",
        "отзывов",
        "отзывов",
        "отзыв",
        "отзыва",
        "отзывов",
    ]


def test_answer_speed_counts_the_newest_reviews():
    now = datetime(2026, 12, 1, 12, tzinfo=UTC)

    def r(day, answer_hours=None, text="ок"):
        posted = datetime(2026, 11, day, 10, tzinfo=UTC) if isinstance(day, int) else day
        answer = posted + timedelta(hours=answer_hours) if answer_hours is not None else None
        return {
            "answered": answer is not None,
            "date": posted.isoformat().replace("+00:00", "Z"),
            "answer_date": answer.isoformat().replace("+00:00", "Z") if answer else "",
            "rating": 5,
            "text": text,
        }

    fresh = r(datetime(2026, 12, 1, 2, tzinfo=UTC))  # posted 10 hours ago, too fresh to judge
    broken = r(29) | {"answered": True, "answer_date": "0001-01-01T00:00:00Z"}
    no_text = r(28, 500, text="")
    fast = [r(d, 6) for d in range(27, 19, -1)]  # 8 answered within a day
    late = [r(d, 30) for d in range(19, 13, -1)]  # 6 answered the next day or later
    silent = [r(d) for d in range(13, 7, -1)]  # 6 without an answer
    # old reviews answered in bulk years later lie beyond the window of the newest 30 with text
    old = [r(datetime(2019, 5, 1, tzinfo=UTC) - timedelta(days=i), 60000) for i in range(40)]
    a = digest.answer_stats([fresh, broken, no_text, *fast, *late, *silent, *old], now=now)
    assert (a["within_day"], a["window"], a["window_from"]) == (8, 30, "2019-04-22")
    assert a["answered"] == 1 + 1 + 8 + 6 + 40 and a["unanswered_negative"] == 0
    [hint] = digest.hints(digest.fit_stats({}, []), a, [], 0)
    assert hint.startswith(
        "В течение суток продавец ответил на 8 из 30 последних отзывов с текстом (с 22.04.2019)."
    )


def test_size_hint_without_a_body_part():
    size = {
        "topic": "size",
        "name": "Размер и посадка",
        "complaints": 4,
        "praise": 0,
        "quotes": [],
        "parts": [],
    }
    answers = {"unanswered_negative": 0, "window": 0, "within_day": 0, "window_from": None}
    [hint] = digest.hints(digest.fit_stats({}, []), answers, [size], 10)
    assert hint == (
        "О размере и посадке пишут в 4 из 10 последних отзывов с текстом. Мерки изделия стоит показать "
        "в карточке, а на такие отзывы агент отвечает по таблице размеров."
    )
