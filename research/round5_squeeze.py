"""Research round 5: volatility-squeeze breakouts. Read-only (the database is opened read_only);
results go to data/research/round5/.

A "squeeze" = the stock was unusually quiet just before the breakout. Measured on the bars up to the
day BEFORE the signal, each against the stock's own past year (250 days):
  bb     Bollinger band width (20 days, 2 sd, as % of the 20 DMA) in its lowest 20%
  atr    ATR(14) as % of price in its lowest 20%
  range  the 20-day high-low range as % of price in its lowest 20%
"Lowest 20%" is the one threshold used for all three, and it is not tuned.

Variants (all with the 3 x ATR stop, 2R target, 60-day max hold, costs):
  all_longs      every long setup (what the app trades today)
  breakouts      the three breakout setups (20/55-day high on volume, and breakout + RS)
  sq_bb / sq_atr / sq_range   breakouts that came out of that kind of squeeze
  sq_any         breakouts with at least one of the three
  sq_2of3        breakouts with at least two of the three
Per trade: avg R, win rate. Account: one Rs 50L account, 10 slots, most liquid first, each period
from a fresh Rs 50L, vs the Nifty 500 (price index) over the same dates.
Periods: IS = before 2023-11-17, OOS = from 2023-11-17, and the last 5 years on its own.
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
for p in (str(HERE.parent.parent), str(HERE.parent), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nse_research.backtest.engine import (_eligible, backtest_symbols, position_size,  # noqa: E402
                                          top_turnover_days, trade_pnl)
from nse_research.backtest.setups import SETUPS, setup_signals  # noqa: E402
from nse_research.data.store import Store  # noqa: E402
from nse_research.indicators.core import add_indicators  # noqa: E402
from nse_research.settings import load_settings  # noqa: E402
from round3_stops import sim  # noqa: E402
from round4_ranking import account  # noqa: E402

log = logging.getLogger("round5")
BREAKOUTS = {"L_breakout_long", "L_breakout_short", "L_breakout_rs"}
PCT, LOOK = 0.20, 250


def low_pct(x: pd.Series) -> pd.Series:
    """True where yesterday's value is in the lowest PCT of the past LOOK days (up to yesterday)."""
    y = x.shift(1)
    q = y.rolling(LOOK, min_periods=200).quantile(PCT)
    return (y <= q) & y.notna()


def run_symbol(sym, px, s, bench, top, market_last):
    cfg, bt = s["scanner"], s["backtest"]
    d = add_indicators(px.sort_values("date").reset_index(drop=True), cfg, bench)
    if len(d) < 2:
        return []
    c = d["close"]
    bbw = 4 * c.rolling(20).std() / c.rolling(20).mean()
    rng20 = (d["high"].rolling(20).max() - d["low"].rolling(20).min()) / c
    f_bb, f_atr, f_rng = low_pct(bbw).to_numpy(), low_pct(d["atr_pct"]).to_numpy(), low_pct(rng20).to_numpy()
    sig = setup_signals(d, cfg, SETUPS)
    elig = _eligible(d, bt, cfg, top).to_numpy()
    o, h, l, cc = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    a = d["atr"].to_numpy(float)
    dates = pd.to_datetime(d["date"]).to_numpy()
    slip = bt["slippage_bps"] / 1e4
    rows = []
    for st in SETUPS:
        if st.side != "long":
            continue
        next_free = 0
        for t in np.where(sig[st.id].to_numpy() & elig)[0]:
            i = t + 1
            if i >= len(d) or (bt["one_trade_per_symbol"] and i < next_free):
                continue
            sp = cc[t] - 3 * a[t]
            out = sim(o, h, l, cc, a, i, "long", sp, 2.0, bt["max_hold_days"], slip)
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
            rows.append({"setup": st.id, "symbol": sym, "entry_date": pd.Timestamp(dates[i]),
                         "exit_date": pd.Timestamp(dates[ex]), "r": (gross - cost) / (abs(entry - sp) * qty),
                         "net_pnl": gross - cost,
                         "turnover": float(d["turnover_avg_cr"].iat[t]) if "turnover_avg_cr" in d else 0.0,
                         "bb": bool(f_bb[t]), "atr": bool(f_atr[t]), "range": bool(f_rng[t])})
    return rows


def bench_stats(bench, lo, hi):
    b = bench.loc[(bench.index >= lo) & (bench.index < hi)]
    if len(b) < 2:
        return {}
    yrs = (b.index[-1] - b.index[0]).days / 365.25
    return {"nifty500_ret_pct_yr": (b.iat[-1] / b.iat[0] - 1) * 100 / yrs,
            "nifty500_max_dd_pct": ((b.cummax() - b) / b.cummax()).max() * 100}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db")
    ap.add_argument("--out")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--cut", default="2023-11-17")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = load_settings()
    out = Path(a.out or s.path("db_path").parent / "research" / "round5")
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
    rows = []
    for k in range(0, len(syms), 100):
        px = store.adjusted_prices(syms[k:k + 100], series=s["universe"]["series"])
        for sym, g in px.groupby("symbol"):
            if len(g) < s["scanner"]["min_history_days"]:
                continue
            try:
                rows += run_symbol(sym, g, s, bench, top.get(sym) if top is not None else None, market_last)
            except Exception as e:  # noqa: BLE001
                log.warning("%s failed: %s", sym, e)
        log.info("%d/%d symbols, %d trades, %.0fs", min(k + 100, len(syms)), len(syms), len(rows), time.time() - t0)
    store.close()
    df = pd.DataFrame(rows)
    df.to_csv(out / "trades.csv.gz", index=False)
    df["n_sq"] = df[["bb", "atr", "range"]].sum(axis=1)
    bo = df.setup.isin(BREAKOUTS)
    variants = {"all_longs": df, "breakouts": df[bo], "sq_bb": df[bo & df.bb], "sq_atr": df[bo & df.atr],
                "sq_range": df[bo & df["range"]], "sq_any": df[bo & (df.n_sq >= 1)], "sq_2of3": df[bo & (df.n_sq >= 2)]}
    cut = pd.Timestamp(a.cut)
    end = df.exit_date.max() + pd.Timedelta(days=1)
    last5 = end - pd.Timedelta(days=round(5 * 365.25))
    periods = {"IS": (df.entry_date.min(), cut), "OOS": (cut, end), "last5y": (last5, end)}
    cap = s["profile"]["capital"]
    tab = []
    for name, x in variants.items():
        x = x.sort_values("turnover", ascending=False).drop_duplicates(["symbol", "entry_date"])
        for per, (lo, hi) in periods.items():
            y = x[(x.entry_date >= lo) & (x.entry_date < hi)]
            acct = account(y, "turnover", cap) if len(y) else {}
            tab.append({"variant": name, "per": per, "trades": len(y), "avg_r": y.r.mean(),
                        "se_r": y.r.std() / np.sqrt(max(len(y), 1)), "win_pct": (y.r > 0).mean() * 100,
                        "acct_taken": acct.get("taken"), "acct_ret_pct_yr": acct.get("ret_pct_yr"),
                        "acct_max_dd_pct": acct.get("max_dd_pct"),
                        **(bench_stats(bench, lo, hi) if bench is not None else {})})
    tab = pd.DataFrame(tab)
    tab.to_csv(out / "results.csv", index=False)
    pd.set_option("display.width", 250)
    txt = tab.set_index(["variant", "per"]).unstack("per").round(3).to_string()
    txt += "\n\nPeriods: " + ", ".join(f"{k} {v[0].date()} to {v[1].date()}" for k, v in periods.items()) + "\n"
    (out / "summary.txt").write_text(txt)
    print(f"done in {time.time() - t0:.0f}s; results in {out}\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
