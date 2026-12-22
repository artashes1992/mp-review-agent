"""Public Wildberries data, no seller key: a product card and its reviews.

Both come from WB's own public hosts and are open to any web page (CORS *): the card from the
basket-NN.wbbasket.ru CDN, the reviews from feedbacks2.wb.ru. The demo page loads them in the visitor's
browser and sends the server only the fields the digest needs; the CLI loads them with these functions.
Buyer names and photos are dropped right away and never reach the model.
"""

import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import httpx

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0 Safari/537.36",
    "Accept": "application/json",
    "Referer": "https://www.wildberries.ru/",
}
FEEDBACK_HOSTS = ["https://feedbacks2.wb.ru", "https://feedbacks1.wb.ru"]
# The last vol (article // 100000) on each basket host, from basket-01 on. Hosts past the table are probed.
BASKET_VOLS = [143, 287, 431, 719, 1007, 1061, 1115, 1169, 1313, 1601, 1655, 1919, 2045, 2189, 2405, 2621,
               2837, 3053, 3269, 3485, 3701, 3917, 4133, 4349, 4565]  # fmt: skip
MAX_BASKET = 60
MAX_REVIEWS = 300  # newest reviews kept for the digest
CARD_KEYS = (
    "nm_id",
    "name",
    "brand",
    "subject",
    "characteristics",
    "colors",
    "size_chart",
    "size_chart_note",
    "description",
)


class WbError(Exception):
    pass


def parse_nm(value: str) -> int | None:
    """An article number or a link to a WB product (any WB domain) -> the article number."""
    s = value.strip()
    if re.fullmatch(r"\d{4,12}", s):
        return int(s)
    m = re.search(r"/catalog/(\d{4,12})(?:/|$|\?)", s)
    return int(m.group(1)) if m else None


def basket_guess(nm: int) -> int | None:
    vol = nm // 100000
    return next((i for i, top in enumerate(BASKET_VOLS, start=1) if vol <= top), None)


def card_url(nm: int, basket: int) -> str:
    return (
        f"https://basket-{basket:02d}.wbbasket.ru/vol{nm // 100000}/part{nm // 1000}/{nm}/info/ru/card.json"
    )


def fetch_card(nm: int, client: httpx.Client) -> dict[str, Any]:
    def get(basket: int) -> dict[str, Any] | None:
        try:
            r = client.get(card_url(nm, basket), headers=HEADERS, timeout=10)
            data = r.json() if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None
        return data if isinstance(data, dict) and data.get("nm_id") == nm else None

    guess = basket_guess(nm)
    if guess and (card := get(guess)):
        return card
    with ThreadPoolExecutor(12) as ex:
        for card in ex.map(get, [b for b in range(1, MAX_BASKET + 1) if b != guess]):
            if card:
                return card
    raise WbError(f"карточка товара {nm} на WB не найдена")


def fetch_feedbacks(imt_id: int, client: httpx.Client) -> dict[str, Any]:
    last = ""
    for host in FEEDBACK_HOSTS:
        try:
            r = client.get(f"{host}/feedbacks/v2/{imt_id}", headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}"
        except (httpx.HTTPError, ValueError) as e:
            last = type(e).__name__
    raise WbError(f"отзывы WB не загрузились: {last}")


def load(nm: int, client: httpx.Client | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Card and reviews of one article, straight from WB."""
    own = client is None
    client = client or httpx.Client(follow_redirects=True)
    try:
        card = fetch_card(nm, client)
        return card, fetch_feedbacks(int(card["imt_id"]), client)
    finally:
        if own:
            client.close()


def trim(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut.rstrip(",;:—-") + "…"


def compact_card(raw: dict[str, Any]) -> dict[str, Any]:
    """The card in the shape the agent's get_product_card returns: characteristics and the size chart."""
    opts = {
        str(o["name"]): str(o["value"])
        for o in raw.get("options") or []
        if isinstance(o, dict) and o.get("name") and o.get("value")
    }
    table = raw.get("sizes_table") or {}
    props = [str(p) for p in table.get("details_props") or []]
    chart = [
        {"размер": v.get("tech_size"), **dict(zip(props, v.get("details") or [], strict=False))}
        for v in table.get("values") or []
        if isinstance(v, dict)
    ]
    card = {
        "nm_id": raw.get("nm_id"),
        "name": raw.get("imt_name"),
        "brand": (raw.get("selling") or {}).get("brand_name"),
        "subject": raw.get("subj_name"),
        "characteristics": opts,
        "colors": raw.get("nm_colors_names"),
        "size_chart": chart,
        "size_chart_note": "обхваты в таблице размеров — мерки тела" if chart else None,
        "description": trim(str(raw.get("description") or ""), 900),
    }
    return {k: v for k, v in card.items() if v}


def review_text(f: dict[str, Any]) -> str:
    parts = [str(f.get("text") or "").strip()]
    if pros := str(f.get("pros") or "").strip():
        parts.append("Достоинства: " + pros)
    if cons := str(f.get("cons") or "").strip():
        parts.append("Недостатки: " + cons)
    return "\n".join(p for p in parts if p)


def reviews(raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Reviews newest first, only the fields the digest uses (no buyer names, no photos)."""
    out = []
    for f in raw.get("feedbacks") or []:
        if not isinstance(f, dict):
            continue
        answer = f.get("answer") if isinstance(f.get("answer"), dict) else None
        rating = f.get("productValuation")
        out.append(
            {
                "id": str(f.get("id") or ""),
                "nm": f.get("nmId"),
                "rating": rating if isinstance(rating, int) and 1 <= rating <= 5 else None,
                "text": review_text(f)[:1500],
                "size": str(f.get("size") or "").strip() or None,
                "color": str(f.get("color") or "").strip() or None,
                "fit": f.get("matchingSize")
                if f.get("matchingSize") in ("ok", "smaller", "bigger")
                else None,
                "date": str(f.get("createdDate") or ""),
                "answered": answer is not None,
                "answer_date": str(answer.get("createDate") or "") if answer else "",
            }
        )
    out.sort(key=lambda r: r["date"], reverse=True)
    return out[:MAX_REVIEWS]
