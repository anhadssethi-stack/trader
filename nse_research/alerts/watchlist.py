"""Your price alerts (the watch list).

Entries you add in the app are kept in data/watchlist.yaml, next to the database and out of git.
Entries in settings.yaml / settings.local.yaml (alerts.watchlist) still work; both lists are used.
Each entry: {symbol, above, below, note, added}. `above` and/or `below` is a raw closing price,
as on your broker's screen. An alert fires on the day the close crosses the level.
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from ..data.adjust import factor_after


def path(settings) -> Path:
    """Next to the database. NSE_RESEARCH_DB (used to open the demo database) moves it too,
    so a demo watch list never mixes with your real one."""
    db = os.environ.get("NSE_RESEARCH_DB")
    return (Path(db).expanduser() if db else settings.path("db_path")).parent / "watchlist.yaml"


def _clean(e: dict) -> dict | None:
    sym = str(e.get("symbol") or "").strip().upper()
    if not sym:
        return None
    out = {"symbol": sym}
    for k in ("above", "below"):
        v = e.get(k)
        if v not in (None, "") and float(v) > 0:
            out[k] = round(float(v), 2)
    if "above" not in out and "below" not in out:
        return None
    if e.get("note"):
        out["note"] = str(e["note"]).strip()
    out["added"] = str(e.get("added") or date.today())
    return out


def load_file(settings) -> list[dict]:
    p = path(settings)
    if not p.exists():
        return []
    with open(p) as f:
        data = yaml.safe_load(f) or []
    return [c for c in (_clean(e) for e in data if isinstance(e, dict)) if c]


def save_file(settings, entries: list[dict]) -> Path:
    p = path(settings)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = [c for c in (_clean(e) for e in entries) if c]
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w") as f:
        f.write("# Your price alerts, edited from the app's Alerts page. One entry per stock.\n")
        yaml.safe_dump(clean, f, sort_keys=False, allow_unicode=True)
    tmp.replace(p)
    return p


def from_settings(settings) -> list[dict]:
    wl = (settings.get("alerts") or {}).get("watchlist") or []
    return [c for c in (_clean({**e, "added": e.get("added", "settings")}) for e in wl) if c]


def load(settings) -> list[dict]:
    """Everything the daily run checks: the app's list, then any in settings files."""
    return load_file(settings) + from_settings(settings)


def in_todays_terms(entries: list[dict], actions) -> list[dict]:
    """Entries with levels set before a split/bonus moved to today's share terms. Entries from
    settings files carry no date, so those are left as written."""
    out = []
    for e in entries:
        day = pd.to_datetime(e.get("added"), errors="coerce")
        f = factor_after(actions, e["symbol"], day) if not pd.isna(day) else 1.0
        out.append(e if f == 1 else {**e, **{k: round(e[k] * f, 2) for k in ("above", "below") if k in e}})
    return out


def add(settings, symbol: str, above: float | None = None, below: float | None = None,
        note: str = "") -> dict:
    """Add or replace the app-list entry for `symbol`. Raises ValueError if no level is given
    or the levels are inconsistent (above must be higher than below)."""
    e = _clean({"symbol": symbol, "above": above, "below": below, "note": note})
    if e is None:
        raise ValueError("Give a symbol and at least one level (above or below).")
    if "above" in e and "below" in e and e["above"] <= e["below"]:
        raise ValueError("The 'above' level must be higher than the 'below' level.")
    rest = [x for x in load_file(settings) if x["symbol"] != e["symbol"]]
    save_file(settings, rest + [e])
    return e


def remove(settings, symbols: list[str]) -> int:
    drop = {s.upper() for s in symbols}
    have = load_file(settings)
    keep = [x for x in have if x["symbol"] not in drop]
    save_file(settings, keep)
    return len(have) - len(keep)


def plan_levels(plan) -> dict:
    """Levels to watch for a BUY/SELL plan: the stop and target 1.
    `plan` is a TradePlan or its to_dict()."""
    g = (lambda k: plan.get(k)) if isinstance(plan, dict) else (lambda k: getattr(plan, k, None))
    t1 = g("t1")
    t1 = (t1.get("price") if isinstance(t1, dict) else getattr(t1, "price", None)) if t1 else None
    stop, side = g("stop"), g("side")
    if stop is None or t1 is None:
        raise ValueError("This plan has no stop or target to watch.")
    note = f"{g('signal')} plan: stop {stop:,.2f}, target 1 {t1:,.2f}"
    if side == "short":
        return {"symbol": g("symbol"), "above": stop, "below": t1, "note": note}
    return {"symbol": g("symbol"), "above": t1, "below": stop, "note": note}
