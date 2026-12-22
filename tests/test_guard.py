from mp_review_agent.guard import check

REVIEW = "Платье маломерит, на мой 46 размер село как 44. Ткань приятная."
CARD = (
    '{"size_chart": [{"size": "46", "bust_cm": 92}, {"size": "48", "bust_cm": 96}], '
    '"composition": "вискоза 95%"}'
)


def codes(reply: str, sources=(REVIEW, CARD)) -> set[str]:
    return {v.code for v in check(reply, list(sources))}


def test_good_reply_passes():
    reply = (
        "Спасибо за отзыв! Жаль, что платье село плотнее, чем вы ожидали. "
        "По таблице размеров при обхвате груди 92 см подходит 46, а при 96 см — 48. "
        "Рады, что ткань понравилась."
    )
    assert codes(reply) == set()


def test_contacts_are_blocked():
    assert "contact" in codes("Напишите нам в Telegram, всё решим.")
    assert "contact" in codes("Подробности на shop-example.ru, спасибо за отзыв.")
    assert "contact" in codes("Пишите на help@example.com, ответим.")
    assert "contact" in codes("Звоните +7 (999) 123-45-67, поможем.")


def test_promises_are_blocked():
    assert "promise" in codes("Мы вернём вам деньги в течение недели.")
    assert "promise" in codes("Дарим промокод на следующую покупку.")
    assert "promise" in codes("Мы отправим вам новое платье.")
    assert "promise" not in codes(
        "Мы обязательно вернемся к этому вопросу и передадим отзыв на производство."
    )


def test_rating_requests_are_blocked():
    assert "rating_request" in codes("Пожалуйста, измените оценку, если вопрос решён.")
    assert "rating_request" in codes("Поставьте, пожалуйста, 5 звёзд.")
    assert "rating_request" in codes("Удалите отзыв, и мы всё решим.")
    assert "rating_request" not in codes("Мы изменили описание, спасибо за ваш отзыв!")
    assert "rating_request" not in codes("Спасибо за отзыв и за высокую оценку!")


def test_numbers_must_come_from_the_review_or_the_tools():
    assert "ungrounded_number" not in codes("Советуем взять 48: при обхвате груди 96 см он сядет свободнее.")
    assert "ungrounded_number" in codes("Советуем взять 50: он больше на 4 см.")
    assert "ungrounded_number" not in codes("Советуем взять на 1 размер больше.")
    assert "ungrounded_number" not in codes("Состав платья — вискоза 95%.")


def test_length_language_and_empty():
    assert "too_long" in codes("Спасибо за отзыв! " * 40)
    assert "not_russian" in codes("Thank you for your feedback!")
    assert codes("   ") == {"empty"}
