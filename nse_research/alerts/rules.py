"""Alert rules. Each rule compares today with the previous run and returns plain alerts,
each with its reason. Nothing here sends anything: see alerts/notify.py.

Kinds (each can be switched off in settings.yaml → alerts.kinds):
- new_signal:    a stock has a BUY or SELL plan today that it didn't have on the previous plan day
- learned_list:  the learned monthly list for a month-end is ready (paper trading, round 6)
- price_level:   a watch-list stock closed above / below a level you set (alerts.watchlist)
- sector_turn:   a sector moved into Leading or Improving, or out of Leading
- investor_deal: a bulk/block deal by a name on your smart-money watch list
- run_problem:   a step of the daily run failed, or the price data is stale
- trade_exit:    a trade you took hit its stop / target, the signal flipped, or it reached the max holding days
  (rules in portfolio/trades.py)
"""
from __future__ import annotations

from datetime import date

import pandas as pd


def alert(kind: str, key: str, title: str, detail: str = "", symbol: str | None = None) -> dict:
    return {"kind": kind, "key": key, "title": title, "detail": detail, "symbol": symbol}


def _money(x) -> str:
    if x is None or x != x:
        return "n/a"
    return f"-₹{-x:,.2f}" if x < 0 else f"₹{x:,.2f}"


PAPER_NOTE = "PAPER ONLY: don't trade this with real money."


def plans_paper_only(settings) -> bool:
    return bool((settings.get("plan_status") or {}).get("paper_only", False))


def learned_lists(made: list[dict]) -> list[dict]:
    """made: from momentum.learned.update."""
    return [alert("learned_list", f"{m['day']:%Y-%m-%d}", f"Learned list for {m['day']:%d %b %Y} is ready (paper only)",
                  f"Top {len(m['top'])}: {', '.join(m['top'])}. The paper portfolio buys at the next open.")
            for m in made]


def new_signals(today: list[dict], previous: list[dict], paper_only: bool = False) -> list[dict]:
    """today / previous: saved plan dicts (TradePlan.to_dict()) for two plan days."""
    before = {p["symbol"]: p["signal"] for p in previous}
    out = []
    for p in today:
        sig = p["signal"]
        if sig not in ("BUY", "SELL") or before.get(p["symbol"]) == sig:
            continue
        t1 = (p.get("t1") or {}).get("price")
        detail = (f"Entry {_money(p['entry_low'])}–{_money(p['entry_high'])}, stop {_money(p.get('stop'))}, "
                  f"T1 {_money(t1)}, qty {p.get('qty', 0):,}. Setups: {', '.join(p.get('setups') or [])}.")
        if p.get("history"):
            detail += " " + p["history"][0]
        title = f"{sig} {p['symbol']}"
        if paper_only:
            title, detail = f"Paper {title}", f"{PAPER_NOTE} {detail}"
        out.append(alert("new_signal", f"{p['symbol']}:{sig}", title, detail, p["symbol"]))
    return out


def price_levels(watchlist: list[dict], closes: pd.DataFrame) -> list[dict]:
    """closes: symbol, close, prev_close (raw prices, as you see them on your broker).
    An alert fires on the day the close crosses the level, not every day it stays beyond it."""
    if not watchlist or closes is None or closes.empty:
        return []
    c = closes.set_index("symbol")
    out = []
    for w in watchlist:
        sym = str(w.get("symbol", "")).upper()
        if sym not in c.index:
            continue
        now, prev = float(c.at[sym, "close"]), c.at[sym, "prev_close"]
        note = f" ({w['note']})" if w.get("note") else ""
        for side, lvl in (("above", w.get("above")), ("below", w.get("below"))):
            if lvl is None:
                continue
            lvl = float(lvl)
            crossed = (now > lvl and (prev != prev or prev <= lvl)) if side == "above" else \
                      (now < lvl and (prev != prev or prev >= lvl))
            if crossed:
                out.append(alert("price_level", f"{sym}:{side}:{lvl:g}",
                                 f"{sym} closed {side} {_money(lvl)}",
                                 f"Close {_money(now)}, previous close {_money(prev)}{note}.", sym))
    return out


def sector_turns(table: pd.DataFrame) -> list[dict]:
    """table: sectors.rotation SectorView.table (needs quadrant and quadrant_prev)."""
    if table is None or table.empty or "quadrant_prev" not in table:
        return []
    out = []
    for r in table.to_dict("records"):
        q, qp = r.get("quadrant"), r.get("quadrant_prev")
        if not q or not qp or q == qp:
            continue
        if q in ("Leading", "Improving") or qp == "Leading":
            out.append(alert("sector_turn", f"{r['sector']}:{qp}>{q}", f"{r['sector']}: {qp} → {q}",
                             f"RS over the ranking window {r['rs_rank_now']:+.1f} pts vs the benchmark, "
                             f"RS momentum {r['rs_momentum']:+.1f} pts, rank {int(r['rank'])}."))
    return out


def investor_deals(deals: pd.DataFrame, day: date) -> list[dict]:
    """deals: smartmoney.tracker.recent_deals output (has known_investor)."""
    if deals is None or deals.empty:
        return []
    d = deals[(deals["known_investor"].notna()) & (pd.to_datetime(deals["date"]).dt.date == day)]
    out = []
    for r in d.to_dict("records"):
        out.append(alert("investor_deal", f"{r['symbol']}:{r['client']}:{r['side']}:{r['qty']:g}",
                         f"{r['known_investor']} {str(r['side']).lower()} {r['symbol']}",
                         f"{r['kind']} deal on {day}: {r['client']} {r['side']} {r['qty']:,.0f} shares at "
                         f"{_money(r['price'])} (₹{r['value_cr']:,.1f} Cr). Deals are reported end of day.",
                         r["symbol"]))
    return out


def run_problems(steps: list[dict], price_day: date | None, expected_day: date | None) -> list[dict]:
    out = [alert("run_problem", f"step:{s['name']}", f"Daily run: '{s['name']}' failed", s.get("message", ""))
           for s in steps if s.get("status") == "failed"]
    if price_day and expected_day and price_day < expected_day:
        out.append(alert("run_problem", "stale", f"Prices are only up to {price_day}",
                         f"Expected {expected_day}. NSE may not have published yet, or every source failed: "
                         "see the Data health page."))
    return out


def filter_kinds(alerts: list[dict], kinds: dict) -> list[dict]:
    return [a for a in alerts if kinds.get(a["kind"], True)]
