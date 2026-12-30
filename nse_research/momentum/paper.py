"""Paper trading the momentum rule: when you started, kept in data/momentum_paper.yaml next to the database
(out of git; the dashboard opens the database read-only, so it writes here instead).

Only the start is stored. Everything after it is worked out from real prices with the fixed rule, so the
tracker can't be tuned after the fact:
- `start_after` is the latest price day when you pressed Start. The paper portfolio is formed at the first
  month-end on or after that day and bought at the next trading day's open, so no result is ever based on
  prices you had already seen.

The learned monthly list (momentum/learned.py) keeps its own start the same way, in data/learned_paper.yaml.
"""
from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import yaml

from . import strategy


def path(settings, name: str = "momentum") -> Path:
    db = os.environ.get("NSE_RESEARCH_DB")
    return (Path(db).expanduser() if db else settings.path("db_path")).parent / f"{name}_paper.yaml"


def load(settings, name: str = "momentum") -> dict | None:
    p = path(settings, name)
    if not p.exists():
        return None
    with open(p) as f:
        d = yaml.safe_load(f) or {}
    return d if d.get("start_after") else None


def start(settings, latest_price_day: date | str, note: str = "", name: str = "momentum") -> dict:
    d = {"start_after": str(pd.Timestamp(latest_price_day).date()),
         "created": datetime.now().isoformat(timespec="seconds"), "note": note or ""}
    p = path(settings, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        f.write(f"# {name.capitalize()} paper trading ({name.capitalize()} page). Delete this file, or press Stop on the page, to reset.\n")
        yaml.safe_dump(d, f, sort_keys=False)
    return d


def stop(settings, name: str = "momentum") -> None:
    p = path(settings, name)
    if p.exists():
        p.unlink()


def first_rebalance(panel: strategy.Panel, start_after) -> pd.Timestamp | None:
    """The first completed month-end on or after `start_after`, or None if it hasn't come yet."""
    s = pd.Timestamp(start_after)
    for d in strategy.month_ends(panel.dates):
        if d >= s:
            return d
    return None
