"""Command line.

mp-review-agent review "Платье маломерит, взяла 46 — село как 44" --nm 100101
mp-review-agent sync wb --limit 10        # dry run unless MP_PUBLISH=1
mp-review-agent wb 123456789              # digest of a WB card's public reviews
mp-review-agent serve --port 8000
"""

import argparse
import json
import sys

from . import config
from .agent import Review, ReviewAgent


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="mp-review-agent", description="Агент ответов на отзывы WB и Ozon")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("review", help="разобрать один отзыв")
    r.add_argument("text")
    r.add_argument("--nm", type=int, help="артикул товара из каталога")
    r.add_argument("--rating", type=int, choices=range(1, 6))
    r.add_argument("--json", action="store_true", help="весь результат с трассой в JSON")
    s = sub.add_parser("sync", help="ответить на новые отзывы маркетплейса")
    s.add_argument("marketplace", choices=["wb", "ozon"])
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--sandbox", action="store_true", help="песочница WB")
    d = sub.add_parser("wb", help="разбор отзывов артикула WB по открытым данным")
    d.add_argument("article", help="артикул или ссылка на товар WB")
    d.add_argument("--limit", type=int, default=60, help="сколько последних отзывов с текстом размечать")
    d.add_argument("--json", action="store_true", help="весь результат в JSON")
    w = sub.add_parser("serve", help="веб-страница и API")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    if a.cmd == "serve":
        import uvicorn

        uvicorn.run("mp_review_agent.api:app", host=a.host, port=a.port)
        return 0

    settings = config.load()
    if a.cmd == "wb":
        return wb_digest(a, settings, ap)
    agent = ReviewAgent(config.make_llm(settings))
    if a.cmd == "review":
        res = agent.run(Review(text=a.text, nm_id=a.nm, rating=a.rating))
        if a.json:
            print(json.dumps(res.as_dict(), ensure_ascii=False, indent=2))
        else:
            print_result(res)
        return 1 if res.error else 0

    from .marketplaces import OzonClient, WbClient
    from .sync import sync

    if a.marketplace == "wb":
        if not settings.wb_token:
            ap.error("нужен WB_TOKEN")
        source = WbClient(settings.wb_token, sandbox=a.sandbox)
    else:
        if not (settings.ozon_client_id and settings.ozon_api_key):
            ap.error("нужны OZON_CLIENT_ID и OZON_API_KEY")
        source = OzonClient(settings.ozon_client_id, settings.ozon_api_key)
    print(
        "Публикация включена"
        if settings.publish
        else "Пробный прогон: ответы не отправляются (MP_PUBLISH=1 — отправлять)"
    )
    for item in sync(source, agent, publish=settings.publish, limit=a.limit):
        d = item.result.decision if item.result else None
        print(f"\n[{item.action}] {item.review.marketplace} {item.review.id}: {item.review.text[:120]}")
        if item.note:
            print("  ", item.note)
        if d:
            print("   ответ:", d.reply)
    return 0


def wb_digest(a: argparse.Namespace, settings: config.Settings, ap: argparse.ArgumentParser) -> int:
    from . import digest, wb_public

    nm = wb_public.parse_nm(a.article)
    if nm is None:
        ap.error("нужен артикул или ссылка на товар WB")
    try:
        card, fb = wb_public.load(nm)
    except wb_public.WbError as e:
        print("Ошибка:", e)
        return 1
    llm = config.make_llm(settings) if settings.gemini_api_key else None
    res = digest.build(card, fb, llm, limit=a.limit)
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print_digest(res)
    return 0


def print_digest(d: dict) -> None:
    p, t, r, fit, ans, lab = d["product"], d["totals"], d["rating"], d["fit"], d["answers"], d["labels"]
    print(" · ".join(str(x) for x in (p["name"], p["brand"], p["subject"], f"артикул {p['nm_id']}") if x))
    print(
        f"Отзывов на WB: {t['reviews']} (с текстом {t['with_text']}), загружено {t['loaded']}, "
        f"артикулов: {t['articles']}"
    )
    dist = " · ".join(f"{k}★ {v}" for k, v in r["distribution"].items())
    print(f"Рейтинг на WB: {r['wb_rating'] or '—'} · {dist}")
    if pct := fit["percent"]:
        print(
            f"Посадка: в размер {pct['ok']}%, маломерит {pct['smaller']}%, большемерит {pct['bigger']}% "
            f"(отметок в загруженных отзывах: {fit['marked']})"
        )
    speed = (
        f"; в течение суток — {ans['within_day']} из {ans['window']} последних отзывов с текстом"
        if ans["window"]
        else ""
    )
    print(
        f"Ответы продавца: {ans['answered']} из {ans['of']}{speed}; "
        f"без ответа на 1–3★: {ans['unanswered_negative']}"
    )
    if lab["error"]:
        print("\nТемы не размечены:", lab["error"])
    else:
        print(f"\nТемы ({lab['labeled']} последних отзывов с текстом, {lab.get('model')}):")
    for tp in d["topics"]:
        parts = ", ".join(f"{k} — {v}" for k, v in tp.get("parts") or [])
        print(
            f"  {tp['name']}: жалоб {tp['complaints']}, похвал {tp['praise']}"
            + (f" · {parts}" if parts else "")
        )
        for q in tp["quotes"]:
            meta = ", ".join(str(x) for x in (q["date"], q["rating"] and f"{q['rating']}★", q["size"]) if x)
            print(f"    «{q['text']}» — {meta}")
    if d["hints"]:
        print("\nПодсказки:")
        for h in d["hints"]:
            print("  -", h)
    if d["negative"]:
        print("\nПоследние отзывы на 1–3★:")
        for n in d["negative"]:
            status = "есть ответ" if n["answered"] else "без ответа"
            print(f"  {n['rating']}★, {n['date']}, {status}: {n['text']}")


def print_result(res) -> None:
    for t in res.trace:
        if t["tool"] == "submit_decision":
            bad = ", ".join(v["code"] for v in t["violations"]) or "ок"
            print(f"  шаг {t['step']}: submit_decision → проверка: {bad}")
        else:
            print(f"  шаг {t['step']}: {t['tool']}({json.dumps(t['args'], ensure_ascii=False)})")
    if res.error:
        print("Ошибка:", res.error)
        return
    d = res.decision
    print(f"\nТональность: {d.sentiment}\nТемы: {', '.join(d.topics) or '—'}")
    print(f"Нужен менеджер: {'да' if d.needs_human else 'нет'} — {d.reason}")
    print(
        ("Черновик для менеджера" if d.needs_human else "Ответ")
        + (" (заблокирован)" if res.blocked else "")
        + ":"
    )
    print(d.reply)
    print(
        f"\n{res.model}, вызовов модели: {res.steps}, "
        f"токены {res.input_tokens}/{res.output_tokens}, {res.latency_ms} мс"
    )


if __name__ == "__main__":
    sys.exit(main())
