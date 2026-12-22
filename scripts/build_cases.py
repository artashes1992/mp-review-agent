"""Join the sampled reviews with the hand labels into eval/cases.jsonl.

Each review is attached to the example-shop card that matches the product it names
(dress -> 100101, cardigan -> 100106 and so on).

Usage: python -I scripts/build_cases.py data/candidates.jsonl eval/labels.tsv > eval/cases.jsonl
"""

import csv
import json
import re
import sys

# product type -> [(pattern, nm_id)], the first matching pattern wins; "" matches anything
CARDS = {
    "dress": [("", 100101)],
    "skirt": [("", 100102)],
    "shirt": [("", 100103)],
    "tee": [("", 100104)],
    "sweater": [("кардиган", 100106), ("водолазк", 100107), ("", 100105)],
    "hoodie": [("", 100108)],
    "jacket": [("пуховик", 100110), ("ветровк", 100111), ("", 100109)],
    "coat": [("", 100112)],
    "jeans": [("", 100113)],
    "leggings": [("", 100114)],
    "trousers": [("шорт", 100116), ("комбинезон", 100117), ("", 100115)],
    "swimsuit": [("", 100118)],
    "homewear": [("пижам", 100120), ("", 100119)],
    "hat": [("", 100121)],
    "scarf": [("", 100122)],
    "bag": [("", 100123)],
}


def card_for(kind: str, text: str) -> int:
    low = text.lower()
    return next(nm for rx, nm in CARDS[kind] if re.search(rx, low))


def main(candidates: str, labels: str) -> None:
    with open(labels, encoding="utf-8", newline="") as f:
        lab = {int(r["row"]): r for r in csv.DictReader(f, delimiter="\t")}
    with open(candidates, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    for n, r in enumerate(rows, 1):
        lb = lab[r["row"]]
        case = {
            "id": f"c{n:03d}",
            "source_row": r["row"],
            "sentiment": r["sentiment"],
            "nm_id": card_for(r["type"], r["text"]),
            "text": r["text"],
            "topics": [t for t in lb["topics"].split(",") if t],
            "needs_human": bool(lb["needs_human_reason"]),
            "human_reason": lb["needs_human_reason"] or None,
        }
        print(json.dumps(case, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
