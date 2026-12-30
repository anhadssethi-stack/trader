"""Your trade journal: trades you actually took, their profit or loss, and exit alerts.

Trades are kept in data/trades.yaml, next to the database and out of git (the dashboard
opens the database read-only, so it writes here instead). Each trade:

  id, symbol, side (long|short), entry_date, entry_price, qty, stop, t1, t2, note, plan_day,
  status (open|closed), exit_date, exit_price, exit_reason, events (exit alerts already sent)

P/L is after brokerage and taxes (the same cost model as the trade plans), before slippage.
Open trades are valued at the latest closing price: this is end-of-day data, not live quotes.

The file keeps each trade as you recorded it. After a split or bonus, `adjusted` works out the
trade in today's share terms (more shares, lower prices, the same money) whenever it is read.
"""
from __future__ import annotations

import math
import os
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

from ..data.adjust import actions_after, shares_after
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


def adjusted(trades: list[dict], store, series) -> list[dict]:
    """Trades in today's share terms (closed trades: the exit day's). Trades with a split or bonus since
    entry come back as copies with `splits` and `recorded` (your original numbers) added; they share
    their `events` list with the original, so alerts recorded on a copy are saved with the original."""
    syms = sorted({t["symbol"] for t in trades})
    actions = store.corp_actions(syms) if syms else None
    series = [series] if isinstance(series, str) else list(series)
    out = []
    for t in trades:
        acts = actions_after(actions, t["symbol"], t["entry_date"], None if t["status"] == "open" else t["exit_date"])
        f = math.prod(a["factor"] for a in acts)
        if not acts or _recorded_after_split(t, f, store, series):
            out.append(t)
            continue
        c = {**t, "events": t.setdefault("events", []),
             "splits": [{"ex_date": str(pd.Timestamp(a["ex_date"]).date()), "factor": a["factor"],
                         "estimated": a["source"] == "gap_inferred"} for a in acts],
             "recorded": {k: t.get(k) for k in ("entry_price", "qty", "stop", "t1", "t2")},
             "entry_price": t["entry_price"] * f, "qty": shares_after(t["qty"], f)}
        for k in ("stop", "t1", "t2"):
            c[k] = None if t.get(k) is None else round(t[k] * f, 2)
        out.append(c)
    return out


def _recorded_after_split(t: dict, factor: float, store, series: list[str]) -> bool:
    """True if the entry price you typed is already split-adjusted (brokers show an adjusted average
    price after the ex-date), judged against the actual price on the entry day."""
    b = store.q(f"SELECT high, low, close FROM prices WHERE symbol = ? AND date <= ? AND series IN "
                f"({','.join('?' * len(series))}) ORDER BY date DESC LIMIT 1", [t["symbol"], t["entry_date"], *series])
    if b.empty:
        return False
    e, hi, lo, close = t["entry_price"], *(float(x) for x in b.iloc[0])
    if lo * 0.99 <= e <= hi * 1.01:
        return False
    return abs(math.log(e / (close * factor))) < abs(math.log(e / close))


def split_note(t: dict) -> str:
    """One plain sentence on what a split/bonus did to an `adjusted` trade."""
    r, days = t["recorded"], " and ".join(f"{date.fromisoformat(s['ex_date']):%d %b %Y}" for s in t["splits"])
    s = (f"{t['symbol']} had a split or bonus on {days}: your {r['qty']:,} shares at {_money(r['entry_price'])} "
         f"are now {t['qty']:,} at {_money(t['entry_price'])}")
    lv = [f"{n} {_money(t[k])}" for k, n in (("stop", "stop"), ("t1", "target 1"), ("t2", "target 2"))
          if t.get(k) is not None]
    s += (", with " + ", ".join(lv) if lv else "") + "."
    if any(x["estimated"] for x in t["splits"]):
        s += " This is estimated from the price drop: check the share count with your broker."
    return s


def table(trades: list[dict], last: dict, costs_cfg: dict) -> pd.DataFrame:
    """One row per trade with P/L. trades: from `adjusted`. last: symbol -> latest close (raw)."""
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


def _day(b: dict) -> str:
    return f"{pd.Timestamp(b['date']):%d %b %Y}"


def _level_hits(t: dict, bars: list[dict]) -> dict:
    """The first bar on which each level was reached: {"stop"|"t1"|"t2": bar}. After the stop was reached
    you should be out, so a target reached later only counts if it is on the latest bar."""
    long_, hits = t["side"] == "long", {}
    for b in bars:
        hi, lo = b.get("high") or b["close"], b.get("low") or b["close"]
        out_already = "stop" in hits
        if t.get("stop") is not None and "stop" not in hits and (lo <= t["stop"] if long_ else hi >= t["stop"]):
            hits["stop"] = b
        for k in ("t1", "t2"):
            if t.get(k) is not None and k not in hits and (hi >= t[k] if long_ else lo <= t[k]) \
                    and (not out_already or b is bars[-1]):
                hits[k] = b
    return hits


def check_exits(trades: list[dict], bars: dict, plans: list[dict], costs_cfg: dict,
                max_days: int | None = None, today: date | None = None) -> list[dict]:
    """Exit alerts for open trades. trades: from `adjusted`. bars: symbol -> every day's {date, close, high,
    low} since entry, oldest first, split-adjusted. All days are checked on every run, so a stop or target
    reached on a day whose prices loaded late is still caught. plans: today's saved plans. Each event (stop,
    t1, t2, flip, time, split) fires once per trade: it is recorded in the trade's `events`, so the caller
    must save the trades afterwards."""
    from ..alerts.rules import alert
    out = []
    opp = {"long": "SELL", "short": "BUY"}
    sig = {p["symbol"]: p["signal"] for p in plans or []}
    for t in trades:
        if t["status"] != "open":
            continue
        bs = [b for b in bars.get(t["symbol"]) or []
              if "date" not in b or pd.Timestamp(b["date"]) >= pd.Timestamp(t["entry_date"])]
        last = bs[-1] if bs else None
        ev = t.setdefault("events", [])
        long_ = t["side"] == "long"
        found = []
        hits = _level_hits(t, bs)
        if t.get("splits") and bs:
            # A level "reached" only because of the split was a false alert: forget it, so a real one still fires.
            wrong = [k for k in ("stop", "t1", "t2") if k in ev and k not in hits
                     and not (k == "t1" and "t2" in hits)]
            for k in wrong:
                ev.remove(k)
            key = "split:" + t["splits"][-1]["ex_date"]
            if key not in ev:
                found.append((key, f"{t['symbol']}: split or bonus — your trade is adjusted",
                              split_note(t) + " Check that any stop or target order with your broker uses the new "
                              "prices." + (" An earlier stop or target alert for this trade was caused by the "
                                           "split: ignore it." if wrong else "")))
        if "stop" in hits:
            b = hits["stop"]
            side, px = ("low", b.get("low") or b["close"]) if long_ else ("high", b.get("high") or b["close"])
            if b is last:
                found.append(("stop", f"{t['symbol']}: stop {_money(t['stop'])} reached — exit",
                              f"Today's {side} {_money(px)}, close {_money(b['close'])}."))
            else:
                did = "sold" if long_ else "bought back"
                found.append(("stop", f"{t['symbol']}: stop {_money(t['stop'])} was reached on {_day(b)} — "
                                      f"check if your broker {did}, or exit",
                              f"That day's {side} {_money(px)}. Latest close {_money(last['close'])}."))
        for k, name in (("t2", "Target 2"), ("t1", "Target 1")):
            if k not in hits or k in ev:
                continue
            b = hits[k]
            side, px = ("high", b.get("high") or b["close"]) if long_ else ("low", b.get("low") or b["close"])
            if b is last:
                found.append((k, f"{t['symbol']}: {name} {_money(t[k])} reached — take profit",
                              f"Today's {side} {_money(px)}, close {_money(b['close'])}."))
            else:
                found.append((k, f"{t['symbol']}: {name} {_money(t[k])} was reached on {_day(b)} — review the trade",
                              f"That day's {side} {_money(px)}. Latest close {_money(last['close'])}."))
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
            if last:
                pnl = pnl_after_costs(t["entry_price"], last["close"], t["qty"], t["side"], costs_cfg)
                detail += f" Your P/L at the {'' if k in hits and hits[k] is last else 'latest '}close: " \
                          f"{_money(pnl)} on {t['qty']:,} shares."
            out.append(alert("trade_exit", f"{t['id']}:{k}", title, detail, t["symbol"]))
    return out
