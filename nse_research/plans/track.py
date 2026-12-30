"""Track record: how the app's own BUY/SELL plans actually did, followed forward on real prices.

Rules (fixed in advance, the same for every plan, so the result can't be tuned after the fact):
- A plan is the one saved by the daily run on its plan day (the `plans` table).
- Entry: the next trading day's OPEN, only if it opens inside the plan's entry zone. If it opens
  outside, the plan is "not filled" and left out of the results (as the plan tells you to skip it).
- Repeats: while a plan for the same stock and direction is still being followed, a new identical
  signal is not counted again.
- Exit: whichever comes first, on daily bars from the entry day on:
    stop   — the day's low (long) / high (short) reaches the stop; exit at the stop, or at the open
             if it gapped through it;
    target — the day's high (long) / low (short) reaches target 1; exit at target 1 (or the open if
             it gapped through);
    time   — still open after `backtest.max_hold_days` trading days; exit at that day's close.
  If the stop and the target are both inside one day's range, the stop is assumed (the cautious choice).
- R = the move in your favour ÷ (entry − stop). ₹ P/L = the plan's quantity, after brokerage and
  taxes (same cost model as the plans), before slippage.
- Splits and bonuses: prices, and the levels and quantity of plans made before the ex-date, are put in
  today's share terms, so a split is never mistaken for a fall.
- Benchmark: Nifty 500 % change from the close before entry to the exit close (or the last close for
  open plans): what you'd have got from the index over the same days.
- Plans still running are shown with their result at the last close, and left out of the totals.
"""
from __future__ import annotations

import pandas as pd

from ..data.adjust import apply_adjustments, factor_after, shares_after
from .trade_plan import pnl_after_costs


def _bars_after(px: pd.DataFrame, day) -> pd.DataFrame:
    return px[px["date"] > pd.Timestamp(day)]


def in_todays_terms(plan: dict, factor: float) -> dict:
    """The plan with its price levels multiplied, and its quantity divided, by a split/bonus factor."""
    if factor == 1:
        return plan
    p = dict(plan)
    for k in ("entry_low", "entry_high", "stop"):
        if p.get(k) is not None:
            p[k] = p[k] * factor
    if (p.get("t1") or {}).get("price") is not None:
        p["t1"] = {**p["t1"], "price": p["t1"]["price"] * factor}
    p["qty"] = shares_after(p.get("qty") or 0, factor)
    return p


def follow(plan: dict, plan_day, px: pd.DataFrame, max_days: int) -> dict:
    """px: one stock's daily bars (date, open, high, low, close) in the same share terms as the plan,
    sorted by date."""
    long_ = plan["side"] == "long"
    stop, t1 = plan.get("stop"), (plan.get("t1") or {}).get("price")
    out = {"symbol": plan["symbol"], "signal": plan["signal"], "side": plan["side"], "plan_day": pd.Timestamp(plan_day),
           "zone_low": plan["entry_low"], "zone_high": plan["entry_high"], "stop": stop, "t1": t1,
           "qty": int(plan.get("qty") or 0), "setups": ", ".join(plan.get("setups") or [])}
    nxt = _bars_after(px, plan_day)
    if stop is None or t1 is None or nxt.empty:
        return {**out, "status": "waiting", "note": "no trading day after the plan yet"}
    first = nxt.iloc[0]
    if not (plan["entry_low"] <= first["open"] <= plan["entry_high"]):
        return {**out, "status": "not filled", "entry_date": first["date"],
                "note": f"opened at {first['open']:,.2f}, outside the entry zone"}
    entry = float(first["open"])
    out.update(entry_date=first["date"], entry=entry)
    for i, b in enumerate(nxt.itertuples(index=False)):
        o, h, l = float(b.open), float(b.high), float(b.low)
        if long_:
            hit_stop, hit_tgt = l <= stop, h >= t1
            stop_px = min(o, stop) if i else stop
            tgt_px = max(o, t1) if i else t1
        else:
            hit_stop, hit_tgt = h >= stop, l <= t1
            stop_px = max(o, stop) if i else stop
            tgt_px = min(o, t1) if i else t1
        if hit_stop:
            return _close(out, b.date, stop_px, "stop", i + 1)
        if hit_tgt:
            return _close(out, b.date, tgt_px, "target", i + 1)
        if i + 1 >= max_days:
            return _close(out, b.date, float(b.close), "time", i + 1)
    last = nxt.iloc[-1]
    return {**out, "status": "open", "exit_date": last["date"], "exit": float(last["close"]), "days": len(nxt)}


def _close(out, d, price, how, days):
    return {**out, "status": "closed", "outcome": how, "exit_date": d, "exit": float(price), "days": days}


def track_record(plans_by_day: dict, prices: pd.DataFrame, bench: pd.DataFrame, settings,
                 actions: pd.DataFrame | None = None) -> pd.DataFrame:
    """plans_by_day: {plan_day: [plan dicts]}; prices: raw bars for the plans' symbols
    (symbol, date, open, high, low, close); bench: Nifty 500 (date, close); actions: splits/bonuses
    (symbol, ex_date, factor)."""
    max_days = int(settings["backtest"]["max_hold_days"])
    costs = settings["costs"]
    prices = apply_adjustments(prices, actions)
    by_sym = {s: g.sort_values("date") for s, g in prices.groupby("symbol")}
    b = bench[["date", "close"]].copy()
    b["date"] = pd.to_datetime(b["date"])
    b = b.sort_values("date").set_index("date")["close"]
    rows, busy = [], {}            # busy: (symbol, side) -> date the tracked plan ends (None = still open)
    for day in sorted(plans_by_day):
        for p in plans_by_day[day]:
            if p.get("signal") not in ("BUY", "SELL") or not p.get("side"):
                continue
            k = (p["symbol"], p["side"])
            if k in busy and (busy[k] is None or busy[k] >= pd.Timestamp(day)):
                continue
            p = in_todays_terms(p, factor_after(actions, p["symbol"], day))
            r = follow(p, day, by_sym.get(p["symbol"], pd.DataFrame(columns=["date", "open", "high", "low", "close"])),
                       max_days)
            if r["status"] in ("closed", "open"):
                busy[k] = r["exit_date"] if r["status"] == "closed" else None
                sgn = 1 if p["side"] == "long" else -1
                risk = abs(r["entry"] - r["stop"])
                r["move_pct"] = (r["exit"] / r["entry"] - 1) * 100 * sgn
                r["r"] = (r["exit"] - r["entry"]) * sgn / risk if risk else None
                r["pnl"] = pnl_after_costs(r["entry"], r["exit"], r["qty"], p["side"], costs)
                b0 = b[b.index < r["entry_date"]]
                b1 = b[b.index <= r["exit_date"]]
                if len(b0) and len(b1):
                    r["nifty_pct"] = (b1.iloc[-1] / b0.iloc[-1] - 1) * 100
                    r["vs_nifty_pp"] = r["move_pct"] - r["nifty_pct"]
            rows.append(r)
    cols = ["plan_day", "symbol", "signal", "side", "status", "outcome", "entry_date", "entry", "stop", "t1",
            "exit_date", "exit", "days", "qty", "move_pct", "r", "pnl", "nifty_pct", "vs_nifty_pp", "note", "setups",
            "zone_low", "zone_high"]
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df:
            df[c] = None
    return df[cols].sort_values("plan_day", ascending=False, kind="stable").reset_index(drop=True)


def summary(tr: pd.DataFrame, min_reliable: int = 30) -> dict:
    c = tr[tr["status"] == "closed"] if len(tr) else tr
    n = len(c)
    s = {"plans": int(len(tr[tr["status"].isin(["closed", "open"])])) if len(tr) else 0, "closed": n,
         "open": int((tr["status"] == "open").sum()) if len(tr) else 0,
         "not_filled": int((tr["status"] == "not filled").sum()) if len(tr) else 0,
         "low_confidence": n < min_reliable, "min_reliable": min_reliable}
    if n:
        s.update(win_rate=float((c["r"] > 0).mean() * 100), avg_r=float(c["r"].mean()),
                 total_pnl=float(c["pnl"].sum()), avg_move_pct=float(c["move_pct"].mean()),
                 avg_nifty_pct=float(c["nifty_pct"].mean()) if c["nifty_pct"].notna().any() else None,
                 beat_nifty_pct=float((c["vs_nifty_pp"] > 0).mean() * 100) if c["vs_nifty_pp"].notna().any() else None,
                 by_outcome=c["outcome"].value_counts().to_dict())
    return s


def summary_text(s: dict) -> str:
    if not s["closed"]:
        return (f"No plan has finished yet ({s['open']} still running, {s['not_filled']} not filled). "
                "The track record fills in as plans hit their target, stop or time limit.")
    t = (f"{s['closed']} finished plans: {s['win_rate']:.0f}% made money, average {s['avg_r']:+.2f}R, "
         f"total {'-' if s['total_pnl'] < 0 else ''}₹{abs(s['total_pnl']):,.0f} after costs")
    if s.get("avg_nifty_pct") is not None:
        t += (f"; average move {s['avg_move_pct']:+.1f}% vs Nifty 500 {s['avg_nifty_pct']:+.1f}% over the same days "
              f"(beat it {s['beat_nifty_pct']:.0f}% of the time)")
    t += f". {s['open']} still running."
    if s["low_confidence"]:
        t += f" LOW CONFIDENCE: fewer than {s['min_reliable']} finished plans, so this can easily be luck."
    return t


def load(store, settings) -> pd.DataFrame:
    """Track record from everything stored: saved plans, raw prices, the benchmark."""
    days = store.plan_days()
    plans = {d: store.plans_on(d)[1] for d in days}
    syms = sorted({p["symbol"] for ps in plans.values() for p in ps if p.get("signal") in ("BUY", "SELL")})
    if not syms:
        return track_record({}, pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close"]),
                            pd.DataFrame(columns=["date", "close"]), settings)
    ser = settings["universe"]["series"]
    ser = [ser] if isinstance(ser, str) else list(ser)
    px = store.q(f"SELECT symbol, date, max(open) open, max(high) high, min(low) low, max(close) close FROM prices "
                 f"WHERE symbol IN ({','.join('?' * len(syms))}) AND series IN ({','.join('?' * len(ser))}) "
                 f"AND date >= ? GROUP BY symbol, date", [*syms, *ser, min(days)])
    bench = store.index_prices(settings["benchmark"]["index_name"])
    return track_record(plans, px, bench, settings, store.corp_actions(syms))
