"""Vercel entry point. Vercel's FastAPI support looks for `app` in app.py at the
project root; the app itself lives in src/mp_review_agent/api.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mp_review_agent.api import app  # noqa: E402

__all__ = ["app"]
