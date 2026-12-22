"""Command line.

mp-review-agent review "Платье маломерит, взяла 46 — село как 44" --nm 100101
mp-review-agent sync wb --limit 10        # dry run unless MP_PUBLISH=1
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
    w = sub.add_parser("serve", help="веб-страница и API")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)

    if a.cmd == "serve":
        import uvicorn

        uvicorn.run("mp_review_agent.api:app", host=a.host, port=a.port)
        return 0

    settings = config.load()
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
