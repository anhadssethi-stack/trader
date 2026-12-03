"""Research round 4: (A) rank each day's long signals so the best fit the 10-slot account,
(B) a monthly-rebalanced momentum portfolio. Read-only: the database is opened read_only and
nothing is written to it. Results go to data/research/round4/.

Both are judged as ONE account with your settings (Rs 50L, 10 slots of at most 10% each,
costs and slippage included, no compounding), separately in-sample (before 2023-11-17) and
out-of-sample (from 2023-11-17), each period starting from a fresh Rs 50L.

A. Signal ranking (3 x ATR stop, 2R target, the PR 13 skip rule on/off). The account takes signals
   in entry-date order and skips any that arrive when all 10 slots are full; on a day with more
   signals than free slots it takes the highest-ranked first. Orders tested:
     turnover   most liquid first (what the backtest does today)
     rs         relative strength vs Nifty 500 (average of the 63- and 126-day RS)
     volume     volume / 20-day average on the signal day
     delivery   delivery % / its 20-day average (missing -> middle)
     combo      average of the three per-day percentile ranks
     random     random order (average of 20 shuffles): the "no skill" yardstick
B. Momentum (no signals): on the last trading day of each month rank eligible stocks (top 500 by
   turnover, close above the 200 DMA) and hold the top 10 from the next open, Rs 5L each.
     mom12      12-month return skipping the last month (12-1), rebalanced monthly
     mom6       6-month return skipping the last month (6-1)
     mom12_buf  12-1, but keep a holding while it is still in the top 20 (less churn)
     mom12_stop 12-1 plus a 3 x ATR stop from entry; a stopped slot stays in cash until next month
     nearhigh   among the top 100 by 12-1 momentum, the 10 closest to their 52-week high
   Compared with buying the Nifty 500 index and holding it over the same period.

Nothing is tuned: the settings are the standard textbook ones, or the ones already in settings.yaml.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent.parent), str(HERE.parent), str(HERE)):   # repo root and this folder
    if p not in sys.path:
        sys.path.insert(0, p)

from nse_research.backtest.engine import (_eligible, backtest_symbols, position_size,  # noqa: E402
                                          top_turnover_days, trade_pnl)
from nse_research.backtest.setups import SETUPS, setup_signals  # noqa: E402
from nse_research.data.store import Store  # noqa: E402
from nse_research.indicators.core import add_indicators  # noqa: E402
from nse_research.settings import load_settings  # noqa: E402
from round3_stops import levels_at, sim  # noqa: E402

log = logging.getLogger("round4")
SLOTS = 10


# ------------------------------------------------------------------ A: signal trades with features
def signal_trades(sym, px, s, bench, top, market_last):
    cfg, bt = s["scanner"], s["backtest"]
    d = add_indicators(px.sort_values("date").reset_index(drop=True), cfg, bench)
    if len(d) < 2:
        return [], None
    sig = setup_signals(d, cfg, SETUPS)
    elig = _eligible(d, bt, cfg, top).to_numpy()
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    a = d["atr"].to_numpy(float)
    dates = pd.to_datetime(d["date"]).to_numpy()
    slip = bt["slippage_bps"] / 1e4
    rs = d[[x for x in ("rs63", "rs126") if x in d]].mean(axis=1).to_numpy(float) if any(
        x in d for x in ("rs63", "rs126")) else np.full(len(d), np.nan)
    vr = d["vol_ratio"].to_numpy(float)
    dr = (d["deliv_pct"] / d["deliv_avg"]).to_numpy(float) if "deliv_avg" in d else np.full(len(d), np.nan)
    cache, rows = {}, []
    for st in SETUPS:
        if st.side != "long":
            continue
        fire = np.where(sig[st.id].to_numpy() & elig)[0]
        for skip in (False, True):
            next_free = 0
            for t in fire:
                i = t + 1
                if i >= len(d) or (bt["one_trade_per_symbol"] and i < next_free):
                    continue
                if t not in cache:
                    cache[t] = levels_at(d, t, cfg, a[t])
                res, _ = cache[t]
                sp = c[t] - 3 * a[t]
                room = (res[0] - c[t]) / (3 * a[t]) if res else np.nan
                if skip and np.isfinite(room) and room < 1.5:
                    continue
                out = sim(o, h, l, c, a, i, "long", sp, 2.0, bt["max_hold_days"], slip)
                if out is None:
                    continue
                ex, xp, reason, entry = out
                next_free = ex + 1
                if reason == "data_end" and market_last is not None and dates[-1] >= market_last:
                    continue
                qty = position_size(entry, sp, s)
                if qty <= 0:
                    continue
                gross, cost = trade_pnl("long", entry, xp, qty, s["costs"])
                rows.append({"skip": skip, "setup": st.id, "symbol": sym,
                             "entry_date": pd.Timestamp(dates[i]), "exit_date": pd.Timestamp(dates[ex]),
                             "r": (gross - cost) / (abs(entry - sp) * qty), "net_pnl": gross - cost,
                             "turnover": float(d["turnover_avg_cr"].iat[t]) if "turnover_avg_cr" in d else 0.0,
                             "rs": rs[t], "volume": vr[t], "delivery": dr[t]})
    return rows, d


def account(t: pd.DataFrame, order: str, cap: float, rng=None) -> dict:
    """One account: take trades by entry date, best-ranked first on each day, skip when full."""
    if t.empty:
        return {"taken": 0}
    t = t.copy()
    if order == "random":
        t["_k"] = rng.random(len(t))
    else:
        t["_k"] = -t[order].fillna(t[order].median() if t[order].notna().any() else 0)
    t = t.sort_values(["entry_date", "_k"])
    open_pos, taken = [], []
    for row in t.itertuples():
        open_pos = [(e, p) for e, p in open_pos if e >= row.entry_date]
        if len(open_pos) >= SLOTS:
            continue
        open_pos.append((row.exit_date, row.net_pnl))
        taken.append(row)
    tk = pd.DataFrame(taken)
    pnl = tk.groupby("exit_date")["net_pnl"].sum().sort_index()
    vals = np.concatenate([[cap], cap + pnl.cumsum().to_numpy()])
    peak = np.maximum.accumulate(vals)
    years = max((t.exit_date.max() - t.entry_date.min()).days / 365.25, 1e-9)
    return {"taken": len(tk), "win_pct": (tk.r > 0).mean() * 100, "avg_r": tk.r.mean(),
            "ret_pct_yr": (vals[-1] / cap - 1) * 100 / years, "max_dd_pct": ((peak - vals) / peak).max() * 100}


def rank_table(df: pd.DataFrame, cut: pd.Timestamp, cap: float) -> pd.DataFrame:
    df = df.sort_values("turnover", ascending=False).drop_duplicates(["skip", "symbol", "entry_date"])
    # per-day percentile ranks for the combo score
    for f in ("rs", "volume", "delivery"):
        df[f + "_pr"] = df.groupby(["skip", "entry_date"])[f].rank(pct=True).fillna(0.5)
    df["combo"] = df[["rs_pr", "volume_pr", "delivery_pr"]].mean(axis=1)
    out = []
    for skip in (False, True):
        for per, x in (("IS", df[(df.skip == skip) & (df.entry_date < cut)]),
                       ("OOS", df[(df.skip == skip) & (df.entry_date >= cut)])):
            for order in ("turnover", "rs", "volume", "delivery", "combo"):
                out.append({"skip": skip, "per": per, "order": order, "signals": len(x), **account(x, order, cap)})
            rr = [account(x, "random", cap, np.random.default_rng(k)) for k in range(20)]
            out.append({"skip": skip, "per": per, "order": "random(avg of 20)", "signals": len(x),
                        **{k: float(np.mean([r[k] for r in rr])) for k in rr[0]}})
    return pd.DataFrame(out)


# ------------------------------------------------------------------ B: momentum portfolio
def momentum(P: dict, elig: pd.DataFrame, bench: pd.Series, s, start, end, variant: str) -> dict:
    O, H, L, C, A, D200 = (P[k] for k in ("open", "high", "low", "close", "atr", "dma200"))
    dates = C.index[(C.index >= start) & (C.index < end)]
    if len(dates) < 30:
        return {}
    cap, slot_val, slip, costs = s["profile"]["capital"], s["profile"]["capital"] / SLOTS, \
        s["backtest"]["slippage_bps"] / 1e4, s["costs"]
    lb = 126 if variant == "mom6" else 252
    mom = C.shift(21) / C.shift(lb) - 1
    hi52 = H.rolling(252, min_periods=200).max()
    month_end = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max()
    reb = set(month_end.values[:-1])            # rebalance after these closes, at the next open
    pos: dict[str, dict] = {}                    # sym -> {qty, entry, stop}
    realized, eq, trades = 0.0, [], []

    def close_pos(sym, px, day):
        nonlocal realized
        p = pos.pop(sym)
        gross, cost = trade_pnl("long", p["entry"], px * (1 - slip), p["qty"], costs)
        realized += gross - cost
        trades.append({"symbol": sym, "entry_date": p["date"], "exit_date": day, "net_pnl": gross - cost,
                       "ret": (gross - cost) / (p["qty"] * p["entry"])})

    lastvalid = C.apply(lambda x: x.last_valid_index())
    target: list[str] | None = None
    for k, day in enumerate(dates):
        if target is not None:                   # rebalance at today's open
            for sym in [x for x in pos if x not in target]:
                px = O.at[day, sym] if np.isfinite(O.at[day, sym]) else C.at[day, sym]
                if np.isfinite(px):
                    close_pos(sym, px, day)
            for sym in target:
                if sym in pos or len(pos) >= SLOTS or not np.isfinite(O.at[day, sym]):
                    continue
                e = O.at[day, sym] * (1 + slip)
                qty = int(slot_val // e)
                if qty > 0:
                    prev = dates[k - 1] if k else day
                    pos[sym] = {"qty": qty, "entry": e, "date": day,
                                "stop": e - 3 * A.at[prev, sym] if variant == "mom12_stop" else -np.inf}
            target = None
        if variant == "mom12_stop":              # stops during the day
            for sym in list(pos):
                st = pos[sym]["stop"]
                if np.isfinite(L.at[day, sym]) and L.at[day, sym] <= st:
                    px = min(O.at[day, sym], st) if pos[sym]["date"] != day else st
                    close_pos(sym, px, day)
        for sym in list(pos):                    # delisted / data ends: exit at its last close
            if day >= lastvalid[sym] and day < dates[-1]:
                close_pos(sym, C[sym].loc[:day].dropna().iat[-1], day)
        mtm = sum(p["qty"] * (C.at[day, sym] - p["entry"]) for sym, p in pos.items() if np.isfinite(C.at[day, sym]))
        eq.append(cap + realized + mtm)
        if day in reb:
            ok = elig.loc[day] & (C.loc[day] > D200.loc[day]) & mom.loc[day].notna()
            m = mom.loc[day][ok].sort_values(ascending=False)
            if variant == "nearhigh":
                top100 = m.index[:100]
                near = (C.loc[day, top100] / hi52.loc[day, top100]).sort_values(ascending=False)
                target = list(near.index[:SLOTS])
            elif variant == "mom12_buf":
                keep = [x for x in pos if x in set(m.index[:20])]
                target = keep + [x for x in m.index if x not in keep][:SLOTS - len(keep)]
            else:
                target = list(m.index[:SLOTS])
    last = dates[-1]
    for sym in list(pos):
        close_pos(sym, C[sym].loc[:last].dropna().iat[-1], last)
    eq[-1] = cap + realized
    vals = np.concatenate([[cap], np.array(eq)])
    peak = np.maximum.accumulate(vals)
    years = (dates[-1] - dates[0]).days / 365.25
    b = bench.loc[(bench.index >= dates[0]) & (bench.index <= dates[-1])]
    tr = pd.DataFrame(trades)
    return {"trades": len(tr), "win_pct": (tr.ret > 0).mean() * 100 if len(tr) else np.nan,
            "avg_trade_ret_pct": tr.ret.mean() * 100 if len(tr) else np.nan,
            "ret_pct_yr": (vals[-1] / cap - 1) * 100 / years, "max_dd_pct": ((peak - vals) / peak).max() * 100,
            "nifty500_ret_pct_yr": (b.iat[-1] / b.iat[0] - 1) * 100 / years if len(b) > 1 else np.nan,
            "nifty500_max_dd_pct": ((b.cummax() - b) / b.cummax()).max() * 100 if len(b) > 1 else np.nan}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db")
    ap.add_argument("--out")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--cut", default="2023-11-17")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = load_settings()
    out = Path(a.out or s.path("db_path").parent / "research" / "round4")
    out.mkdir(parents=True, exist_ok=True)
    store = Store(a.db or s.path("db_path"), read_only=True)
    t0 = time.time()
    funds = store.fund_symbols()
    syms = [x for x in (a.symbols or backtest_symbols(s, store)) if x not in funds]
    bidx = store.index_prices(s["benchmark"]["index_name"])
    bench = bidx.set_index("date")["close"] if not bidx.empty else None
    last = store.last_price_date()
    market_last = np.datetime64(pd.Timestamp(last)) if last is not None else None
    top = top_turnover_days(store, s) if s["backtest"]["universe"] == "top_turnover" else None
    if top is not None:
        syms = [x for x in syms if x in top]
    rows, panel, eligp = [], {k: {} for k in ("open", "high", "low", "close", "atr", "dma200")}, {}
    for k in range(0, len(syms), 100):
        px = store.adjusted_prices(syms[k:k + 100], series=s["universe"]["series"])
        for sym, g in px.groupby("symbol"):
            if len(g) < s["scanner"]["min_history_days"]:
                continue
            try:
                r, d = signal_trades(sym, g, s, bench, top.get(sym) if top is not None else None, market_last)
            except Exception as e:  # noqa: BLE001
                log.warning("%s failed: %s", sym, e)
                continue
            rows += r
            if d is not None:
                idx = pd.to_datetime(d["date"])
                for col, key in (("open", "open"), ("high", "high"), ("low", "low"), ("close", "close"),
                                 ("atr", "atr"), ("dma200", "dma200")):
                    panel[key][sym] = pd.Series(d[col].to_numpy(float), index=idx)
                eligp[sym] = pd.Series(_eligible(d, s["backtest"], s["scanner"],
                                                 top.get(sym) if top is not None else None).to_numpy(), index=idx)
        log.info("%d/%d symbols, %d trades, %.0fs", min(k + 100, len(syms)), len(syms), len(rows), time.time() - t0)
    store.close()
    cut = pd.Timestamp(a.cut)
    cap = s["profile"]["capital"]
    df = pd.DataFrame(rows)
    df.to_csv(out / "signal_trades.csv.gz", index=False)
    A = rank_table(df, cut, cap)
    A.to_csv(out / "ranking.csv", index=False)
    log.info("ranking done, %.0fs; building momentum panel", time.time() - t0)
    P = {k: pd.DataFrame(v).sort_index() for k, v in panel.items()}
    E = pd.DataFrame(eligp).reindex(P["close"].index).fillna(False).astype(bool)
    start, end = P["close"].index[0] + pd.Timedelta(days=400), P["close"].index[-1] + pd.Timedelta(days=1)
    B = []
    for v in ("mom12", "mom6", "mom12_buf", "mom12_stop", "nearhigh"):
        for per, (lo, hi) in (("IS", (start, cut)), ("OOS", (cut, end))):
            B.append({"variant": v, "per": per, **momentum(P, E, bench, s, lo, hi, v)})
        log.info("momentum %s done, %.0fs", v, time.time() - t0)
    B = pd.DataFrame(B)
    B.to_csv(out / "momentum.csv", index=False)
    pd.set_option("display.width", 250)
    txt = ("A. Signal ranking: one Rs 50L account, 10 slots (3xATR stop, 2R target)\n"
           + A.set_index(["skip", "order", "per"]).unstack("per").round(2).to_string()
           + "\n\nB. Momentum portfolio (top 10, Rs 5L each, monthly rebalance), vs Nifty 500 buy-and-hold\n"
           + B.set_index(["variant", "per"]).unstack("per").round(2).to_string()
           + f"\n\nIS = {start.date()} to {cut.date()}, OOS = {cut.date()} to {P['close'].index[-1].date()}\n")
    (out / "summary.txt").write_text(txt)
    print(f"done in {time.time() - t0:.0f}s; results in {out}\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
