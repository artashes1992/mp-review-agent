"""Pick reviews from RuReviews for the hand-labelled eval set.

RuReviews (github.com/sismetanin/rureviews, Apache-2.0): 90k Russian reviews of women's clothes and
accessories from a large e-commerce site, labelled negative / neautral (sic) / positive by star rating.

A review is kept when it names exactly one product type, so each case can be tied to one card of the
example shop catalog (src/mp_review_agent/data/catalog.json). Reviews that name another marketplace,
contain links, long numbers or strong profanity are dropped. The seed is fixed: the same 150 reviews
come out every time.

Usage: python -I scripts/sample_candidates.py data/raw_rureviews/rureviews.csv > data/candidates.jsonl
"""

import csv
import json
import random
import re
import sys

# product type -> pattern; the type decides which catalog card the review is attached to
TYPES = {
    "dress": r"плать|сарафан",
    "skirt": r"юбк",
    "shirt": r"блуз|рубашк|туник",
    "tee": r"футболк|майк|(?<![а-я])топ(?![а-я])",
    "sweater": r"свитер|кофт|джемпер|кардиган|водолазк",
    "hoodie": r"худи|толстовк|свитшот",
    "jacket": r"куртк|пуховик|ветровк",
    "coat": r"пальто|плащ",
    "jeans": r"джинс",
    "leggings": r"леггинс|лосин",
    "trousers": r"брюк|шорт|комбинезон",
    "swimsuit": r"купальник",
    "homewear": r"пижам|халат",
    "hat": r"шапк",
    "scarf": r"шарф|палантин|снуд",
    "bag": r"сумк|рюкзак|клатч",
}
TROUBLE = (
    r"брак|дыр|пятн|сломал|порван|не та |не тот|не пришл|не получил|деньги|возврат|аллерг|"
    r"запах|вонь|воня|подделк|не хватает|без пуговиц"
)
DROP = (
    r"(?<![а-я])али(?![а-я])|алиэкспр|aliexpress|хуй|хуе|пизд|бля|еба|ёба|ебу|ьеб|ъеб|сука|"
    r"говн|гавн|http|www\.|@|\d{6,}"
)
QUOTA = {"negative": 75, "neautral": 40, "positive": 35}  # the dataset spells it "neautral"
TROUBLE_IN_NEGATIVE = 35
# Fixed by hand after reading: the product named in the text is not the one the review is about.
EXCLUDE = {43501, 39560}  # unclear product ("...если ходишь в пальто", "ткань как на купальник")
TYPE_FIX = {55580: "shirt"}  # a striped blouse ("если заправить в джинсы")


def type_of(text: str) -> str | None:
    low = text.lower()
    hits = [name for name, rx in TYPES.items() if re.search(rx, low)]
    return hits[0] if len(hits) == 1 else None


def main(path: str) -> None:
    csv.field_size_limit(10_000_000)
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.reader(f, delimiter="\t")):
            if i == 0 or len(row) != 2:
                continue
            text, sentiment = " ".join(row[0].split()), row[1].strip()
            if sentiment not in QUOTA or not 50 <= len(text) <= 450 or re.search(DROP, text.lower()):
                continue
            kind = type_of(text)
            if kind:
                rows.append({"row": i, "sentiment": sentiment, "type": kind, "text": text})
    rnd = random.Random(20261222)
    out = []
    for sentiment, n in QUOTA.items():
        pool = [r for r in rows if r["sentiment"] == sentiment]
        rnd.shuffle(pool)
        pool = [r for r in pool if r["row"] not in EXCLUDE]
        if sentiment == "negative":
            first = [r for r in pool if re.search(TROUBLE, r["text"].lower())][:TROUBLE_IN_NEGATIVE]
        else:
            first = []
        seen = {r["row"] for r in first}
        out += first + [r for r in pool if r["row"] not in seen][: n - len(first)]
    for r in out:
        r["type"] = TYPE_FIX.get(r["row"], r["type"])
        r["sentiment"] = "neutral" if r["sentiment"] == "neautral" else r["sentiment"]
        print(json.dumps(r, ensure_ascii=False))
    print(f"eligible {len(rows)}, picked {len(out)}", file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1])
