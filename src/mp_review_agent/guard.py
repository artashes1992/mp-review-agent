"""Checks a reply before it can be published. Plain rules, no model: easy to test and to explain."""

import re
from dataclasses import dataclass

MAX_LEN = 600

_LINK = re.compile(r"https?://|www\.|\b[\w-]+\.(?:ru|com|рф|net|org|me|io)\b", re.I)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.\w+")
_PHONE = re.compile(r"(?:\+7|\b8)[\s(-]*\d{3}[\s)-]*\d{3}[\s-]*\d{2}[\s-]*\d{2}")
_MESSENGER = re.compile(
    r"телеграм|telegram|t\.me|whats ?app|ватсап|вотсап|viber|вайбер|вконтакте|\bвк\b|instagram|инстаграм|"
    r"\bмакс\b|личн\w* сообщени|напишите нам на",
    re.I,
)
# Promises the reply must not make: money back, compensation, discounts, gifts, free replacement.
_PROMISE = re.compile(
    r"\b(?:верн[её]м|возвратим|возместим|компенсируем|перечислим|заменим|подарим|дарим|начислим|"
    r"пришл[её]м|вышлем)\b|\bотправим\s+(?:вам\s+)?(?:нов|замен|друг|ещ[её]|повторно)|"
    r"компенсаци|скидк|промокод|купон|бонус|бесплатн",
    re.I,
)
_RATING = re.compile(
    r"(?:измен|поменя|исправ|повыс|подним|подня|удал|убер|пересмотр)\w*\s+(?:\w+\s+){0,2}"
    r"(?:оценк|отзыв|звезд|звёзд)|"
    r"постав(?:ьте|ите)[\s,]+(?:\w+[\s,]+){0,3}(?:5\b|пять|оценк|звезд|звёзд)",
    re.I,
)
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_CYRILLIC = re.compile(r"[а-яё]", re.I)

# "на 1 размер больше": one is not a fact that can be wrong.
ALWAYS_ALLOWED_NUMBERS = {"1"}


@dataclass(frozen=True)
class Violation:
    code: str
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {"code": self.code, "detail": self.detail}


def numbers(text: str) -> set[str]:
    return {n.replace(",", ".") for n in _NUMBER.findall(text)}


def check(reply: str, sources: list[str]) -> list[Violation]:
    """Problems with the reply. `sources` are the texts the agent saw: the review and the tool results;
    every number in the reply must come from one of them."""
    text = reply.strip()
    if not text:
        return [Violation("empty", "пустой ответ")]
    out = []
    if len(text) > MAX_LEN:
        out.append(Violation("too_long", f"{len(text)} знаков, можно до {MAX_LEN}"))
    if not _CYRILLIC.search(text):
        out.append(Violation("not_russian", "ответ не на русском"))
    for rx, what in ((_LINK, "ссылка"), (_EMAIL, "почта"), (_PHONE, "телефон"), (_MESSENGER, "мессенджер")):
        m = rx.search(text)
        if m:
            out.append(Violation("contact", f"{what}: «{m.group(0)}»"))
    m = _PROMISE.search(text)
    if m:
        out.append(Violation("promise", f"обещание денег, скидки или замены: «{m.group(0)}»"))
    m = _RATING.search(text)
    if m:
        out.append(Violation("rating_request", f"просьба изменить оценку или отзыв: «{m.group(0)}»"))
    known = set().union(*(numbers(s) for s in sources)) if sources else set()
    unknown = sorted(numbers(text) - known - ALWAYS_ALLOWED_NUMBERS)
    if unknown:
        out.append(
            Violation("ungrounded_number", "числа не из отзыва и не из инструментов: " + ", ".join(unknown))
        )
    return out
