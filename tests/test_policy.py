import pytest

from mp_review_agent import policy


def test_all_sections_are_parsed():
    titles = [s.title for s in policy.index().sections]
    assert len(titles) == 14
    assert titles[0] == "Общий тон ответа"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("маломерит, взяла размер больше", "Размер и посадка"),
        ("дырка на рукаве, брак", "Брак и повреждения"),
        ("верните деньги", "Деньги"),
        ("посылка не пришла", "Доставка"),
        ("воняет химией", "Запах"),
        ("спасибо, всё отлично", "Положительные отзывы"),
        ("аллергия на ткань, сыпь", "Здоровье"),
        ("на фото выглядит лучше", "Не как на фото"),
        ("прислали другой цвет", "Пришёл не тот товар"),
    ],
)
def test_search_finds_the_right_section(query, expected):
    found = [s["title"] for s in policy.search(query, k=2)]
    assert any(t.startswith(expected) for t in found), found


def test_search_returns_nothing_for_unrelated_words():
    assert policy.search("квантовая хромодинамика") == []
