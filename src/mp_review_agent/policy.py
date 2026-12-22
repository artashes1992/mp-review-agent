"""BM25 search over the shop's reply rules (data/policy.md), one document per "## " section."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import snowballstemmer

_stemmer = snowballstemmer.stemmer("russian")
_WORD = re.compile(r"[а-яёa-z0-9]+")


# Short function words: they match every section and drown the useful terms.
_STOP = set(
    [
        "и",
        "в",
        "во",
        "не",
        "на",
        "с",
        "со",
        "по",
        "за",
        "к",
        "ко",
        "у",
        "о",
        "об",
        "от",
        "до",
        "из",
        "для",
        "а",
        "но",
        "да",
        "же",
        "ли",
        "бы",
        "что",
        "как",
        "так",
        "это",
        "то",
        "все",
        "всё",
        "я",
        "мы",
        "вы",
        "он",
        "она",
        "они",
        "оно",
        "его",
        "ее",
        "её",
        "их",
        "мне",
        "нам",
        "вам",
        "меня",
        "очень",
        "уже",
        "еще",
        "ещё",
        "был",
        "была",
        "было",
        "были",
    ]
)


def tokens(text: str) -> list[str]:
    words = [w for w in _WORD.findall(text.lower().replace("ё", "е")) if w not in _STOP]
    return _stemmer.stemWords(words)


@dataclass(frozen=True)
class Section:
    title: str
    text: str


def parse_sections(markdown: str) -> list[Section]:
    sections = []
    for block in re.split(r"^## ", markdown, flags=re.M)[1:]:
        title, _, body = block.partition("\n")
        sections.append(Section(title.strip(), " ".join(body.split())))
    return sections


class Bm25:
    """Plain Okapi BM25. Titles are counted twice: they list the situations a section covers."""

    def __init__(self, sections: list[Section], k1: float = 1.5, b: float = 0.75) -> None:
        self.sections = sections
        self.k1, self.b = k1, b
        self.docs = [Counter(tokens(s.title) * 2 + tokens(s.text)) for s in sections]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 2) -> list[tuple[Section, float]]:
        q = set(tokens(query))
        scored = []
        for sec, doc, length in zip(self.sections, self.docs, self.lengths, strict=True):
            score = 0.0
            for term in q & doc.keys():
                tf = doc[term]
                norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                score += self.idf[term] * tf * (self.k1 + 1) / norm
            if score > 0:
                scored.append((sec, score))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


@lru_cache(maxsize=1)
def index() -> Bm25:
    md = resources.files("mp_review_agent").joinpath("data/policy.md").read_text("utf-8")
    return Bm25(parse_sections(md))


def search(query: str, k: int = 2) -> list[dict[str, str]]:
    return [{"title": s.title, "text": s.text} for s, _ in index().search(query, k)]
