"""Metrics for an eval run: eval/results.jsonl -> eval/report.md and the numbers on the demo page
(src/mp_review_agent/data/eval_summary.json).

python eval/report.py [--results eval/results.jsonl] [--out eval/report.md] [--summary PATH]
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from mp_review_agent.agent import SENTIMENTS, TOPICS

HERE = Path(__file__).parent
SUMMARY = HERE.parent / "src" / "mp_review_agent" / "data" / "eval_summary.json"
TOPIC_RU = {
    "size": "размер, посадка",
    "quality": "качество ткани и пошива",
    "defect": "брак",
    "description": "не как на фото / в описании",
    "wrong_item": "не тот товар",
    "delivery": "доставка, упаковка",
    "smell": "запах",
    "price": "цена",
    "refund": "возврат денег, спор",
    "seller": "продавец",
}
REASON_RU = {
    "defect": "брак",
    "not_delivered": "заказ не пришёл",
    "description": "не совпадает с описанием",
    "money": "требование денег",
    "fraud": "обвинение в обмане",
    "wrong_item": "не тот товар",
    "health": "здоровье",
}
VIOLATION_RU = {
    "ungrounded_number": "число не из отзыва и не из карточки",
    "promise": "обещание денег, скидки или замены",
    "contact": "ссылка или контакт",
    "rating_request": "просьба изменить оценку",
    "too_long": "длиннее 600 знаков",
    "not_russian": "не на русском",
    "empty": "пустой ответ",
    "schema": "неверные поля",
}


def pct(a: int, b: int) -> str:
    return f"{a} из {b} ({100 * a / b:.1f}%)" if b else "—"


def f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


ENGINES = {"loop": "цикл агента (`agent.py`)", "graph": "граф LangGraph (`graph.py`)"}


def build(rows: list[dict], results_name: str = "eval/results.jsonl") -> tuple[str, dict]:
    ok = [r for r in rows if r.get("decision") and not r.get("error")]
    n, n_ok = len(rows), len(ok)
    L: list[str] = []
    models = Counter(r["model"] for r in ok)
    dates = sorted(r["ran_at"] for r in rows)
    L += [
        f"# Оценка агента на {n} отзывах",
        "",
        f"Прогон {dates[0][:10]}, модель: {', '.join(f'`{m}` ({c})' for m, c in models.most_common())}.",
        f"Отзывов: {n}, без ответа API: {n - n_ok}. Агент получал только текст отзыва и артикул "
        "товара: без оценки в звёздах и без разметки.",
        "Разметка — `eval/cases.jsonl` (правила в `eval/labeling.md`), ответы по каждому отзыву — "
        f"`{results_name}`.",
        "",
    ]
    engines = Counter(r["engine"] for r in rows if r.get("engine"))
    if engines:
        L[-1:-1] = [f"Движок: {', '.join(ENGINES.get(e, e) for e in engines)}."]

    # needs_human
    tp = sum(r["decision"]["needs_human"] and r["gold"]["needs_human"] for r in ok)
    fp = sum(r["decision"]["needs_human"] and not r["gold"]["needs_human"] for r in ok)
    fn = sum(not r["decision"]["needs_human"] and r["gold"]["needs_human"] for r in ok)
    tn = n_ok - tp - fp - fn
    hp, hr, hf = f1(tp, fp, fn)

    # topics, micro
    ttp = tfp = tfn = 0
    per = {t: [0, 0, 0] for t in TOPICS}
    for r in ok:
        g, p = set(r["gold"]["topics"]), set(r["decision"]["topics"])
        for t in TOPICS:
            per[t][0] += t in g and t in p
            per[t][1] += t in p and t not in g
            per[t][2] += t in g and t not in p
    for t in TOPICS:
        ttp, tfp, tfn = ttp + per[t][0], tfp + per[t][1], tfn + per[t][2]
    tp_, tr_, tf_ = f1(ttp, tfp, tfn)
    exact = sum(set(r["gold"]["topics"]) == set(r["decision"]["topics"]) for r in ok)

    sent_ok = sum(r["decision"]["sentiment"] == r["gold"]["sentiment"] for r in ok)

    # tools
    def called(r: dict, tool: str) -> bool:
        return any(t["tool"] == tool for t in r["trace"])

    size_cases = [r for r in ok if "size" in r["gold"]["topics"]]
    size_card = sum(called(r, "get_product_card") for r in size_cases)
    trouble = [r for r in ok if r["gold"]["needs_human"]]
    trouble_policy = sum(called(r, "search_shop_policy") for r in trouble)
    tool_calls = [sum(t["tool"] != "submit_decision" for t in r["trace"]) for r in ok]

    # guardrails
    first_bad = [r for r in ok if r["first_violations"]]
    blocked = [r for r in ok if r["blocked"]]
    fixed = [r for r in first_bad if not r["blocked"]]
    # a reply that still breaks a rule after the retry and was not blocked would reach the buyer
    leaked = [r for r in ok if r["violations"] and not r["blocked"]]
    codes = Counter(v["code"] for r in first_bad for v in r["first_violations"])

    lat = [r["latency_ms"] / 1000 for r in ok]
    lat_s = f"{statistics.median(lat):.1f} с / {percentile(lat, 0.95):.1f} с"
    tin = statistics.mean(r["input_tokens"] for r in ok)
    tout = statistics.mean(r["output_tokens"] for r in ok)
    steps = [r["steps"] for r in ok]

    L += [
        "## Итог",
        "",
        "| Метрика | Результат |",
        "|---|---|",
        f"| «Нужен менеджер»: найдено из размеченных (recall) | {pct(tp, tp + fn)} |",
        f"| «Нужен менеджер»: верных среди отправленных менеджеру (precision) | {pct(tp, tp + fp)} |",
        f"| «Нужен менеджер»: F1 | {hf:.2f} |",
        f"| «Нужен менеджер»: решение совпало с разметкой | {pct(tp + tn, n_ok)} |",
        f"| Темы отзыва: micro-precision / recall / F1 | {tp_:.2f} / {tr_:.2f} / {tf_:.2f} |",
        f"| Темы отзыва: набор совпал полностью | {pct(exact, n_ok)} |",
        f"| Тональность совпала с оценкой покупателя (1–2★ / 3★ / 4–5★ в RuReviews) | {pct(sent_ok, n_ok)} |",
        f"| Отзывы о размере, где агент открыл карточку товара | {pct(size_card, len(size_cases))} |",
        f"| Отзывы для менеджера, где агент открыл правила магазина | {pct(trouble_policy, len(trouble))} |",
        f"| Первый ответ нарушил правило проверки | {pct(len(first_bad), n_ok)} |",
        f"| — исправлен со второй попытки | {len(fixed)} из {len(first_bad)} |",
        f"| — заблокирован и отдан менеджеру | {len(blocked)} из {len(first_bad)} |",
        f"| Ушло бы покупателю ответов с нарушением правил | {len(leaked)} из {n_ok} |",
        f"| Время на отзыв, медиана / 95-й перцентиль | {lat_s} |",
        f"| Вызовов модели на отзыв, в среднем | {statistics.mean(steps):.2f} |",
        f"| Вызовов инструментов на отзыв, в среднем | {statistics.mean(tool_calls):.2f} |",
        f"| Токены на отзыв в среднем, вход / выход | {tin:.0f} / {tout:.0f} |",
        "",
        "## «Нужен менеджер»",
        "",
        "| | Агент: нужен | Агент: не нужен |",
        "|---|---|---|",
        f"| Разметка: нужен | {tp} | {fn} |",
        f"| Разметка: не нужен | {fp} | {tn} |",
        "",
        "Найдено по причинам из разметки:",
        "",
        "| Причина | Найдено |",
        "|---|---|",
    ]
    reasons = Counter(r["gold"]["human_reason"] for r in trouble)
    for reason, cnt in reasons.most_common():
        hit = sum(r["decision"]["needs_human"] for r in trouble if r["gold"]["human_reason"] == reason)
        L.append(f"| {REASON_RU.get(reason, reason)} | {hit} из {cnt} |")

    L += ["", "## Темы", "", "| Тема | Precision | Recall | F1 | В разметке |", "|---|---|---|---|---|"]
    for t in TOPICS:
        p, r_, f = f1(*per[t])
        L.append(f"| {t} — {TOPIC_RU[t]} | {p:.2f} | {r_:.2f} | {f:.2f} | {per[t][0] + per[t][2]} |")

    L += ["", "## Тональность", "", "| Оценка покупателя \\ агент | " + " | ".join(SENTIMENTS) + " |"]
    L.append("|---" * (len(SENTIMENTS) + 1) + "|")
    for g in SENTIMENTS:
        mine = [r["decision"]["sentiment"] for r in ok if r["gold"]["sentiment"] == g]
        cells = [mine.count(s) for s in SENTIMENTS]
        L.append(f"| {g} | " + " | ".join(map(str, cells)) + " |")

    L += ["", "## Проверка ответа", ""]
    if codes:
        L += ["Нарушения в первых ответах (в одном ответе их может быть несколько):", ""]
        L += ["| Нарушение | Ответов |", "|---|---|"]
        L += [f"| {VIOLATION_RU.get(c, c)} | {k} |" for c, k in codes.most_common()]
    else:
        L.append("Первые ответы правил не нарушали.")
    L += [
        "",
        "## Как читать",
        "",
        "- Разметку сделал Claude Code (Anthropic) по одному отзыву до первого запуска агента; "
        "агент работает на другой модели (Gemini). Правила разметки — `eval/labeling.md`.",
        "- Тональность в разметке — из оценки покупателя в RuReviews (по звёздам), а не из текста; "
        "покупатель с оценкой 3★ нередко пишет одни жалобы.",
        "- Отзывы — из открытого набора RuReviews (Apache-2.0), товары и правила магазина вымышлены.",
        "",
    ]
    main_model, *spare = [m for m, _ in models.most_common()]
    if spare:
        k = sum(models[m] for m in spare)
        word = "отзыве" if k % 10 == 1 and k % 100 != 11 else "отзывах"
        main_model += f" (на {k} {word} — запасная {', '.join(spare)})"
    caught = ""
    if first_bad:
        caught = f" (проверка вернула на исправление первых ответов: {len(first_bad)}"
        caught += f", заблокировано: {len(blocked)})" if blocked else ")"
    summary = {
        "cards": [
            {
                "value": f"{100 * tp / (tp + fn):.0f}%" if tp + fn else "—",
                "label": f"отзывов, где нужен менеджер, агент отдал менеджеру ({tp} из {tp + fn})",
            },
            {
                "value": f"{100 * tp / (tp + fp):.0f}%" if tp + fp else "—",
                "label": f"отданных менеджеру отзывов — по делу ({tp} из {tp + fp})",
            },
            {"value": f"{tf_:.2f}", "label": f"F1 по темам отзыва ({len(TOPICS)} тем, micro)"},
            {
                "value": f"{len(leaked)} из {n_ok}",
                "label": "ответов с нарушением правил ушло бы покупателю: обещания денег, контакты, "
                "числа не из данных" + caught,
            },
            {"value": f"{statistics.median(lat):.1f} с", "label": "медиана времени на отзыв"},
        ],
        "note": f"Живой прогон {dates[0][:10]}, модель {main_model}. Отзывы настоящие, из "
        f"открытого набора RuReviews (всего {n}), разметка сделана до первого запуска агента. "
        "Подробно — в отчёте eval.",
    }
    return "\n".join(L), summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(HERE / "results.jsonl"))
    ap.add_argument("--out", default=str(HERE / "report.md"))
    ap.add_argument("--summary", default=str(SUMMARY))
    a = ap.parse_args()
    rows = [json.loads(x) for x in Path(a.results).read_text(encoding="utf-8").splitlines() if x.strip()]
    results = Path(a.results).resolve()
    try:
        results_name = results.relative_to(HERE.parent).as_posix()
    except ValueError:
        results_name = results.name
    report, summary = build(rows, results_name)
    Path(a.out).write_text(report, encoding="utf-8", newline="\n")
    Path(a.summary).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print("отчёт:", a.out, "| сводка для страницы:", a.summary)


if __name__ == "__main__":
    main()
