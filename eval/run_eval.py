"""Run the agent on the labelled reviews and save one JSON line per review.

    python eval/run_eval.py                       # all 150, results in eval/results.jsonl
    python eval/run_eval.py --limit 10 --out eval/runs/try.jsonl
    python eval/run_eval.py --resume              # skip reviews that already have a result
    python eval/run_eval.py --engine graph        # the LangGraph engine instead of the loop
    LLM_PROVIDER=openai python eval/run_eval.py --interval 0 --out eval/runs/local.jsonl   # Ollama

The agent gets only the review text and the article number: no star rating, no labels.
Calls are spaced out (--interval) to stay inside the free Gemini quota.
"""

import argparse
import dataclasses
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from mp_review_agent import config
from mp_review_agent.agent import Review

HERE = Path(__file__).parent


class Paced:
    """Starts model calls at least `interval` seconds apart. The waiting is counted in `slept`
    so that it can be taken out of the latency."""

    def __init__(self, llm, interval: float) -> None:
        self.llm, self.interval, self.last, self.slept = llm, interval, 0.0, 0.0

    def generate(self, **kw):
        wait = self.last + self.interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
            self.slept += wait
        self.last = time.monotonic()
        return self.llm.generate(**kw)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(HERE / "cases.jsonl"))
    ap.add_argument("--out", default=str(HERE / "results.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", default="", help="c001,c017")
    ap.add_argument("--interval", type=float, default=4.0, help="seconds between model calls")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--engine", choices=["loop", "graph"], help="default: AGENT_ENGINE or loop")
    a = ap.parse_args()

    cases = read_jsonl(Path(a.cases))
    if a.ids:
        wanted = set(a.ids.split(","))
        cases = [c for c in cases if c["id"] in wanted]
    if a.limit:
        cases = cases[: a.limit]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.resume and out.exists():
        # failed ones are run again: drop their old lines
        old = [r for r in read_jsonl(out) if not r.get("error")]
        done = {r["id"] for r in old}
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in old), encoding="utf-8")
    elif out.exists():
        out.unlink()

    s = config.load()
    if a.engine:
        s = dataclasses.replace(s, engine=a.engine)
    paced = Paced(config.make_llm(s), a.interval)
    agent = config.make_agent(s, llm=paced)
    todo = [c for c in cases if c["id"] not in done]
    spare = f", запасные {s.fallback_models}" if s.llm_provider == "gemini" else ""
    print(f"движок {s.engine}, модель {config.model_name(s)}{spare}, случаев {len(todo)}", flush=True)
    for i, c in enumerate(todo, 1):
        paced.slept = 0.0
        res = agent.run(Review(text=c["text"], nm_id=c["nm_id"], id=c["id"]))
        res.latency_ms -= round(paced.slept * 1000)  # pacing for the quota is not the agent's time
        row = {
            "id": c["id"],
            "ran_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "engine": s.engine,
            "gold": {k: c[k] for k in ("sentiment", "topics", "needs_human", "human_reason")},
            **res.as_dict(),
        }
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        d = res.decision
        mark = (
            f"ОШИБКА {res.error[:90]}"
            if res.error
            else f"{d.sentiment[:3]} human={int(d.needs_human)}/{int(c['needs_human'])} "
            f"topics={','.join(d.topics)} | gold={','.join(c['topics'])}"
            + (" БЛОК" if res.blocked else "")
            + (f" retry:{res.first_violations[0]['code']}" if res.guard_retries else "")
        )
        print(f"[{i}/{len(todo)}] {c['id']} {mark} {res.latency_ms} мс", flush=True)
    print("готово:", out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
