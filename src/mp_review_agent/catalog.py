"""Product cards of the example shop (data/catalog.json)."""

import json
from functools import lru_cache
from importlib import resources
from typing import Any


@lru_cache(maxsize=1)
def _load() -> dict[str, Any]:
    raw = resources.files("mp_review_agent").joinpath("data/catalog.json").read_text("utf-8")
    return json.loads(raw)


def products() -> list[dict[str, Any]]:
    """Short list for the web page: article number and name."""
    return [{"nm_id": p["nm_id"], "name": p["name"]} for p in _load()["products"]]


def get_card(nm_id: int) -> dict[str, Any] | None:
    """The full card with its size chart filled in, or None if there is no such product."""
    data = _load()
    for p in data["products"]:
        if p["nm_id"] == nm_id:
            card = {k: v for k, v in p.items() if k != "size_chart"}
            if p.get("size_chart"):
                card["size_chart"] = data["size_charts"][p["size_chart"]]
            return card
    return None
