"""Your trade journal: trades you actually took, their profit or loss, and exit alerts.

Trades are kept in data/trades.yaml, next to the database and out of git (the dashboard
opens the database read-only, so it writes here instead). Each trade:

  id, symbol, side (long|short), entry_date, entry_price, qty, stop, t1, t2, note, plan_day,
  status (open|closed), exit_date, exit_price, exit_reason, events (exit alerts already sent)

P/L is after brokerage and taxes (the same cost model as the trade plans), before slippage.
Open trades are valued at the latest closing price: this is end-of-day data, not live quotes.
"""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from ..plans.trade_plan import pnl_after_costs

EXIT_REASONS = ["Target 1", "Target 2", "Stop loss", "Signal changed", "Time limit", "My own decision"]


def path(settings) -> Path:
    db = os.environ.get("NSE_RESEARCH_DB")
    return (Path(db).expanduser() if db else settings.path("db_path")).parent / "trades.yaml"


def load(settings) -> list[dict]:
    p = path(settings)
    if not p.exists():
        return []
    with open(p) as f:
        data = yaml.safe_load(f) or []
    return [t for t in data if isinstance(t, dict) and t.get("id")]


def save(settings, trades: list[dict]) -> Path:
    p = path(settings)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    with open(tmp, "w") as f:
        f.write("# Your trades, recorded from the app (Trade plans → I took this trade; My trades page).\n")
        yaml.safe_dump(trades, f, sort_keys=False, allow_unicode=True)
    tmp.replace(p)
    return p


def _num(x):
    return None if x is None or x == "" or (isinstance(x, float) and x != x) else round(float(x), 2)


def open_trade(settings, symbol: str, side: str, entry_price: float, qty: int, entry_date: date | str | None = None,
               stop: float | None = None, t1: float | None = None, t2: float | None = None,
               note: str = "", plan_day: str | None = None) -> dict:
    sym = str(symbol or "").strip().upper()
    if not sym:
        raise ValueError("Give the stock symbol.")
    if side not in ("long", "short"):
        raise ValueError("Side must be long (bought) or short (sold).")
    if not entry_price or float(entry_price) <= 0 or not qty or int(qty) <= 0:
        raise ValueError("Give the price you paid and the quantity (both above zero).")
    entry_price, stop = float(entry_price), _num(stop)
    if stop is not None and ((side == "long" and stop >= entry_price) or (side == "short" and stop <= entry_price)):
        raise ValueError("The stop must be below your entry for a buy, or above it for a short.")
    d = str(entry_date or date.today())
    trades = load(settings)
    n = sum(1 for t in trades if t["symbol"] == sym and t["entry_date"] == d) + 1
    t = {"id": f"{sym}-{d}-{n}", "symbol": sym, "side": side, "entry_date": d,
         "entry_price": round(entry_price, 2), "qty": int(qty), "stop": stop, "t1": _num(t1), "t2": _num(t2),
         "note": note or "", "plan_day": str(plan_day) if plan_day else None, "status": "open",
         "exit_date": None, "exit_price": None, "exit_reason": None, "events": []}
    save(settings, trades + [t])
    return t


def close_trade(settings, trade_id: str, exit_price: float, exit_date: date | str | None = None,
                reason: str = "My own decision") -> dict:
    if not exit_price or float(exit_price) <= 0:
        raise ValueError("Give the price you sold (or bought back) at.")
    trades = load(settings)
    for t in trades:
        if t["id"] == trade_id:
            if t["status"] != "open":
                raise ValueError(f"{trade_id} is already closed.")
            t.update(status="closed", exit_price=round(float(exit_price), 2),
                     exit_date=str(exit_date or date.today()), exit_reason=reason)
            save(settings, trades)
            return t
    raise ValueError(f"No trade {trade_id}.")


def delete_trade(settings, trade_id: str) -> bool:
    trades = load(settings)
    keep = [t for t in trades if t["id"] != trade_id]
    save(settings, keep)
    return len(keep) < len(trades)


def table(trades: list[dict], last: dict, costs_cfg: dict) -> pd.DataFrame:
    """One row per trade with P/L. last: symbol -> latest close (raw)."""
    rows = []
    for t in trades:
        is_open = t["status"] == "open"
        price = last.get(t["symbol"]) if is_open else t["exit_price"]
        e, q, sgn = t["entry_price"], t["qty"], (1 if t["side"] == "long" else -1)
        pnl = pnl_after_costs(e, price, q, t["side"], costs_cfg) if price else None
        risk = abs(e - t["stop"]) * q if t.get("stop") else None
        end = pd.Timestamp.today().normalize() if is_open else pd.Timestamp(t["exit_date"])
        rows.append({
            "id": t["id"], "symbol": t["symbol"], "side": "BUY" if t["side"] == "long" else "SELL (short)",
            "status": t["status"], "entry_date": t["entry_date"], "entry_price": e, "qty": q,
            "invested": e * q, "price": price, "stop": t.get("stop"), "t1": t.get("t1"), "t2": t.get("t2"),
            "move_pct": (price / e - 1) * 100 * sgn if price else None,
            "pnl": pnl, "r": (pnl / risk) if (pnl is not None and risk) else None,
            "days": int((end - pd.Timestamp(t["entry_date"])).days),
            "exit_date": t.get("exit_date"), "exit_reason": t.get("exit_reason"), "note": t.get("note", ""),
        })
    return pd.DataFrame(rows)


def summary(tab: pd.DataFrame) -> dict:
    if tab.empty:
        return {"open": 0, "invested": 0.0, "unrealised": 0.0, "closed": 0, "realised": 0.0,
                "wins": 0, "win_rate": None}
    o, c = tab[tab["status"] == "open"], tab[tab["status"] == "closed"]
    wins = int((c["pnl"] > 0).sum())
    return {"open": len(o), "invested": float(o["invested"].sum()),
            "unrealised": float(o["pnl"].fillna(0).sum()), "closed": len(c),
            "realised": float(c["pnl"].fillna(0).sum()), "wins": wins,
            "win_rate": wins / len(c) * 100 if len(c) else None}


def _money(x) -> str:
    return f"-₹{-x:,.2f}" if x < 0 else f"₹{x:,.2f}"


def check_exits(trades: list[dict], bars: dict, plans: list[dict], costs_cfg: dict,
                max_days: int | None = None, today: date | None = None) -> list[dict]:
    """Exit alerts for open trades. bars: symbol -> {close, high, low} for the latest day (raw prices).
    plans: today's saved plans. Each event (stop, t1, t2, flip, time) fires once per trade: it is
    recorded in the trade's `events`, so the caller must save `trades` afterwards."""
    from ..alerts.rules import alert
    out = []
    opp = {"long": "SELL", "short": "BUY"}
    sig = {p["symbol"]: p["signal"] for p in plans or []}
    for t in trades:
        if t["status"] != "open":
            continue
        b = bars.get(t["symbol"])
        ev = t.setdefault("events", [])
        long_ = t["side"] == "long"
        found = []
        if b:
            hi, lo, close = b.get("high") or b["close"], b.get("low") or b["close"], b["close"]
            if t.get("stop") is not None and (lo <= t["stop"] if long_ else hi >= t["stop"]):
                found.append(("stop", f"{t['symbol']}: stop {_money(t['stop'])} reached — exit",
                              f"Today's {'low' if long_ else 'high'} {_money(lo if long_ else hi)}, "
                              f"close {_money(close)}."))
            for k, name in (("t2", "Target 2"), ("t1", "Target 1")):
                lvl = t.get(k)
                if lvl is not None and (hi >= lvl if long_ else lo <= lvl) and k not in ev:
                    found.append((k, f"{t['symbol']}: {name} {_money(lvl)} reached — take profit",
                                  f"Today's {'high' if long_ else 'low'} {_money(hi if long_ else lo)}, "
                                  f"close {_money(close)}."))
                    if k == "t2" and "t1" not in ev:
                        ev.append("t1")          # T2 implies T1; don't send both
        if sig.get(t["symbol"]) == opp[t["side"]]:
            found.append(("flip", f"{t['symbol']}: the app now says {opp[t['side']]} — consider exiting",
                          "Today's trade plan for this stock points the other way."))
        if max_days and today and (today - date.fromisoformat(t["entry_date"])).days >= max_days:
            found.append(("time", f"{t['symbol']}: held {max_days}+ days — review the trade",
                          "It has reached your maximum holding period."))
        for k, title, detail in found:
            if k in ev:
                continue
            ev.append(k)
            if b:
                pnl = pnl_after_costs(t["entry_price"], b["close"], t["qty"], t["side"], costs_cfg)
                detail += f" Your P/L at the close: {_money(pnl)} on {t['qty']:,} shares."
            out.append(alert("trade_exit", f"{t['id']}:{k}", title, detail, t["symbol"]))
    return out
