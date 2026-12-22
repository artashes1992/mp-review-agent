from mp_review_agent import catalog


def test_card_has_its_size_chart():
    card = catalog.get_card(100101)
    assert card["name"].startswith("Платье")
    assert [row["size"] for row in card["size_chart"]] == ["42", "44", "46", "48", "50", "52"]


def test_unknown_product():
    assert catalog.get_card(1) is None


def test_product_list():
    items = catalog.products()
    assert len(items) == 23
    assert {"nm_id", "name"} == set(items[0])
