import httpx
import pytest
import respx

from mp_review_agent import wb_public

NM = 123456789  # vol 1234 -> basket-09 by the table
CARD = {
    "nm_id": NM,
    "imt_id": 987654,
    "imt_name": "Платье миди из льна",
    "subj_name": "Платья",
    "selling": {"brand_name": "Тестовый бренд", "supplier_id": 1},
    "options": [{"name": "Состав", "value": "лён 100%"}, {"name": "Длина изделия", "value": "120 см"}],
    "sizes_table": {
        "details_props": ["RU", "Обхват груди, в см"],
        "values": [
            {"tech_size": "S", "chrt_id": 1, "details": ["44", "86-90"]},
            {"tech_size": "M", "chrt_id": 2, "details": ["46", "90-94"]},
        ],
    },
    "nm_colors_names": "голубой",
    "description": "Свободное платье. " * 100,
}


def fb(**over):
    item = {
        "id": "a1",
        "nmId": NM,
        "text": "Маломерит в груди",
        "pros": "ткань",
        "cons": "",
        "productValuation": 3,
        "size": "M",
        "color": "голубой",
        "matchingSize": "smaller",
        "createdDate": "2026-12-01T10:00:00Z",
        "answer": None,
        "wbUserDetails": {"name": "Покупатель"},
        "photos": [{"fullSizeUri": "x"}],
    }
    return {**item, **over}


def test_parse_nm():
    assert wb_public.parse_nm(" 123456789 ") == NM
    assert wb_public.parse_nm("https://www.wildberries.ru/catalog/123456789/detail.aspx?size=1") == NM
    assert wb_public.parse_nm("wildberries.by/catalog/123456789/feedbacks") == NM
    assert wb_public.parse_nm("платье") is None
    assert wb_public.parse_nm("12") is None


def test_basket_guess_and_url():
    assert wb_public.basket_guess(3783957) == 1  # vol 37
    assert wb_public.basket_guess(151000000) == 10  # vol 1510
    assert wb_public.basket_guess(223558069) == 15  # vol 2235
    assert wb_public.basket_guess(999_999_999) is None  # past the table: hosts are probed
    assert wb_public.card_url(NM, 10) == (
        "https://basket-10.wbbasket.ru/vol1234/part123456/123456789/info/ru/card.json"
    )


@respx.mock
def test_fetch_card_from_guessed_host():
    route = respx.get(wb_public.card_url(NM, 9)).mock(return_value=httpx.Response(200, json=CARD))
    with httpx.Client() as c:
        assert wb_public.fetch_card(NM, c)["imt_id"] == 987654
    assert route.call_count == 1


@respx.mock
def test_fetch_card_probes_other_hosts():
    respx.get(wb_public.card_url(NM, 33)).mock(return_value=httpx.Response(200, json=CARD))
    respx.get(url__regex=r"https://basket-\d+\.wbbasket\.ru/.*").mock(return_value=httpx.Response(404))
    with httpx.Client() as c:
        assert wb_public.fetch_card(NM, c)["nm_id"] == NM


@respx.mock
def test_fetch_card_checks_the_article():
    other = {**CARD, "nm_id": 1}
    respx.get(url__regex=r"https://basket-\d+\.wbbasket\.ru/.*").mock(
        return_value=httpx.Response(200, json=other)
    )
    with httpx.Client() as c, pytest.raises(wb_public.WbError):
        wb_public.fetch_card(NM, c)


@respx.mock
def test_fetch_feedbacks_falls_back_to_second_host():
    respx.get("https://feedbacks2.wb.ru/feedbacks/v2/987654").mock(return_value=httpx.Response(502))
    respx.get("https://feedbacks1.wb.ru/feedbacks/v2/987654").mock(
        return_value=httpx.Response(200, json={"feedbacks": [fb()]})
    )
    with httpx.Client() as c:
        assert len(wb_public.fetch_feedbacks(987654, c)["feedbacks"]) == 1


@respx.mock
def test_fetch_feedbacks_error():
    respx.get(url__regex=r"https://feedbacks\d\.wb\.ru/.*").mock(return_value=httpx.Response(500))
    with httpx.Client() as c, pytest.raises(wb_public.WbError, match="HTTP 500"):
        wb_public.fetch_feedbacks(987654, c)


def test_compact_card():
    card = wb_public.compact_card(CARD)
    assert card["name"] == "Платье миди из льна" and card["brand"] == "Тестовый бренд"
    assert card["characteristics"]["Состав"] == "лён 100%"
    assert card["size_chart"][1] == {"размер": "M", "RU": "46", "Обхват груди, в см": "90-94"}
    assert len(card["description"]) <= 901 and card["description"].endswith("…")
    assert set(card) <= set(wb_public.CARD_KEYS)


def test_reviews_newest_first_without_names():
    raw = {
        "feedbacks": [
            fb(id="old", createdDate="2026-01-01T00:00:00Z", answer={"text": "Спасибо", "createDate": "x"}),
            fb(id="new", productValuation=9, matchingSize="", cons="узко"),
            "мусор",
        ]
    }
    out = wb_public.reviews(raw)
    assert [r["id"] for r in out] == ["new", "old"]
    assert out[0]["text"] == "Маломерит в груди\nДостоинства: ткань\nНедостатки: узко"
    assert out[0]["rating"] is None and out[0]["fit"] is None
    assert out[1]["answered"] is True and out[1]["fit"] == "smaller"
    assert "Покупатель" not in str(out) and "fullSizeUri" not in str(out)
