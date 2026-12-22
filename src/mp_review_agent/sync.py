"""Answer unanswered marketplace reviews.

Only a reply that passed the checks and does not need a manager is ever posted, and only when
publishing is switched on (MP_PUBLISH=1). Everything else is a dry run: the plan is printed, nothing is sent.
"""

from dataclasses import dataclass
from typing import Protocol

from .agent import AgentResult, Review, ReviewAgent
from .marketplaces import MarketplaceError, MpReview


class ReviewSource(Protocol):
    def unanswered(self, limit: int = 50) -> list[MpReview]: ...

    def answer(self, review_id: str, text: str) -> None: ...


@dataclass
class SyncItem:
    review: MpReview
    result: AgentResult | None
    action: str  # published | dry_run | manager | skipped | error
    note: str = ""


def sync(source: ReviewSource, agent: ReviewAgent, publish: bool, limit: int = 20) -> list[SyncItem]:
    items = []
    for r in source.unanswered(limit):
        if not r.text.strip():
            items.append(SyncItem(r, None, "skipped", "в отзыве нет текста"))
            continue
        res = agent.run(
            Review(text=r.text, nm_id=r.product_id, rating=r.rating, product_name=r.product_name, id=r.id)
        )
        d = res.decision
        if res.error or d is None:
            items.append(SyncItem(r, res, "error", res.error or "нет решения"))
        elif res.blocked or d.needs_human:
            items.append(SyncItem(r, res, "manager", d.reason))
        elif not publish:
            items.append(SyncItem(r, res, "dry_run", "MP_PUBLISH не включён"))
        else:
            try:
                source.answer(r.id, d.reply)
                items.append(SyncItem(r, res, "published"))
            except MarketplaceError as e:
                items.append(SyncItem(r, res, "error", str(e)))
    return items
