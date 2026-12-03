"""Research round 3: better stop-loss methods, with and without the 1.5R resistance skip rule.

Read-only: opens the database with read_only=True and writes nothing to it. Results go
to data/research/round3/.

Same entries as the backtest (next day's open after the signal), same 60-day max hold and costs.
The target is 2R (R = this variant's own stop distance) except where noted. Stop levels
are worked out from the signal-day close, as the trade plans do, using only bars up to
the signal day. Support/resistance are found exactly as the scanner does
(indicators/levels.py).

  atr3        baseline: entry - 3 x ATR
  struct      just below the nearest support (swing low): support - 0.5 x ATR; no support -> atr3
  hybrid      the closer of the struct stop and the 3 x ATR stop, never tighter than 1.5 x ATR
  setup       breakouts: below the breakout level (prior 20/55-day high) - 0.5 x ATR;
              all other long setups (MA/trend/volume): below the 50 DMA - 0.5 x ATR
              (shorts mirrored: above the breakdown level / 50 DMA)
  trail       atr3 start; once +1R is reached the stop moves to breakeven, then trails at
              highest high since entry - 3 x ATR (a chandelier). No fixed target.
  time15/20   atr3 + 2R target, but exit at the close of day 15 (20) if +1R hasn't been reached

Each is run without and with the skip rule (skip a long if the nearest resistance is under
1.5R away, R = that variant's own stop distance; shorts: support under 1.5R). Results are in R
and in rupees (2% risk sizing, 10% position cap), because R alone isn't comparable across
stops of different widths when the position cap binds.

Overfitting guard: every parameter is taken from the brief or settings.yaml, with nothing tuned
on the results. Judge on out-of-sample (entries from 2023-11-17, as in rounds 1 and 2).
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nse_research.backtest.engine import (_eligible, backtest_symbols, position_size,  # noqa: E402
                                          top_turnover_days, trade_pnl)
from nse_research.backtest.setups import SETUPS, setup_signals  # noqa: E402
from nse_research.backtest.stats import max_drawdown_r, portfolio_curve  # noqa: E402
from nse_research.data.store import Store  # noqa: E402
from nse_research.indicators.core import add_indicators  # noqa: E402
from nse_research.indicators.levels import find_levels  # noqa: E402
from nse_research.settings import load_settings  # noqa: E402

log = logging.getLogger("round3")
STOPS = ["atr3", "struct", "hybrid", "setup", "trail", "time15", "time20"]
BUF = 0.5          # ATR buffer beyond a level
MIN_ATR = 1.5      # hybrid: never tighter than this
SKIP_R = 1.5       # skip rule
BREAKOUT_N = {"L_breakout_long": 55, "L_breakout_short": 20, "L_breakout_rs": 20,
              "S_breakdown_long": 55, "S_breakdown_short": 20}


def levels_at(d, t, cfg, atr):
    lo = max(0, t + 1 - cfg["sr_lookback_days"])
    lv = find_levels(d.iloc[lo:t + 1], cfg["pivot_window"], cfg["sr_lookback_days"], cfg["sr_cluster_atr"], atr)
    c = float(d["close"].iat[t])
    res = sorted(x.price for x in lv if x.price >= c)
    sup = sorted((x.price for x in lv if x.price < c), reverse=True)
    return res, sup


def stop_price(kind, setup_id, side, close, atr, sup_near, res_near, d, t):
    """Initial stop price for a variant (from the signal-day close). None = can't place it."""
    sgn = 1 if side == "long" else -1
    atr_stop = close - sgn * 3 * atr
    if kind in ("atr3", "trail", "time15", "time20"):
        return atr_stop
    near = sup_near if side == "long" else res_near           # level on the stop side
    struct = None if near is None else near - sgn * BUF * atr
    if kind == "struct":
        return struct if struct is not None else atr_stop
    if kind == "hybrid":
        dist = 3 * atr if struct is None else min(abs(close - struct), 3 * atr)
        return close - sgn * max(dist, MIN_ATR * atr)
    if kind == "setup":
        n = BREAKOUT_N.get(setup_id)
        col = (f"high{n}" if side == "long" else f"low{n}") if n else "dma50"
        lvl = float(d[col].iat[t]) if col in d else np.nan
        if not np.isfinite(lvl) or (close - lvl) * sgn <= 0:   # level on the wrong side: use the ATR stop
            return atr_stop
        return lvl - sgn * BUF * atr
    raise ValueError(kind)


def sim(o, h, l, c, a, i, side, stop0, target_r, max_hold, slip, trail=False, time_stop=None):
    """Enter at the open of bar i; return (exit_idx, exit_price, reason, entry) or None if the
    open is already beyond the stop. Same-bar stop and target counts as the stop (as the engine)."""
    n = len(o)
    sgn = 1.0 if side == "long" else -1.0
    entry = o[i] * (1 + sgn * slip)
    risk = (entry - stop0) * sgn
    if risk <= 0:
        return None
    end = min(i + max_hold, n)
    # work in "long space": multiply by sgn so a short looks like a long
    oo, cc = sgn * o[i:end], sgn * c[i:end]
    hi = sgn * h[i:end] if side == "long" else -l[i:end]
    lo = sgn * l[i:end] if side == "long" else -h[i:end]
    E, S0 = sgn * entry, sgn * stop0
    T = E + target_r * risk if target_r else np.inf
    stop = np.full(len(oo), S0)
    if trail and len(oo) > 1:
        hh = np.maximum.accumulate(hi)
        reached = hh >= E + risk
        chand = hh - 3 * a[i:end]
        prev = np.where(reached, np.maximum(E, chand), S0)    # set from bars up to t-1
        stop[1:] = prev[:-1]
        stop = np.maximum.accumulate(np.maximum(stop, S0))
    gap_stop, gap_tgt = oo <= stop, oo >= T
    hit_stop, hit_tgt = lo <= stop, hi >= T
    gap_stop[0] = gap_tgt[0] = False
    evt = gap_stop | gap_tgt | hit_stop | hit_tgt
    k = int(np.argmax(evt)) if evt.any() else -1
    if time_stop and (k < 0 or k >= time_stop) and len(oo) >= time_stop:
        if hi[:time_stop].max() < E + risk:
            k, px, reason = time_stop - 1, cc[time_stop - 1], "time_stop"
            return i + k, float(sgn * px * (1 - sgn * slip)), reason, float(entry)
    if k >= 0:
        if gap_stop[k]:
            px, reason = oo[k], "stop"
        elif gap_tgt[k]:
            px, reason = oo[k], "target"
        elif hit_stop[k]:
            px, reason = stop[k], "stop"
        else:
            px, reason = T, "target"
        if reason == "stop" and stop[k] > S0:
            reason = "trail"
    else:
        k = len(oo) - 1
        px = cc[k]
        reason = "time" if i + max_hold <= n else "data_end"
    return i + k, float(sgn * px * (1 - sgn * slip)), reason, float(entry)


def run_symbol(sym, px, s, bench, fno, top, market_last):
    cfg, bt = s["scanner"], s["backtest"]
    d = add_indicators(px.sort_values("date").reset_index(drop=True), cfg, bench)
    if len(d) < 2:
        return []
    sig = setup_signals(d, cfg, SETUPS)
    elig = _eligible(d, bt, cfg, top).to_numpy()
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    a = d["atr"].to_numpy(float)
    dates = pd.to_datetime(d["date"]).to_numpy()
    slip = bt["slippage_bps"] / 1e4
    cache = {}
    rows = []
    for st in SETUPS:
        if st.needs_fno and sym not in fno:
            continue
        sgn = 1 if st.side == "long" else -1
        fire = np.where(sig[st.id].to_numpy() & elig)[0]
        for kind in STOPS:
            for skip in (False, True):
                next_free = 0
                for t in fire:
                    i = t + 1
                    if i >= len(d) or (bt["one_trade_per_symbol"] and i < next_free):
                        continue
                    if t not in cache:
                        cache[t] = levels_at(d, t, cfg, a[t])
                    res, sup = cache[t]
                    sp = stop_price(kind, st.id, st.side, c[t], a[t], sup[0] if sup else None,
                                    res[0] if res else None, d, t)
                    risk_c = abs(c[t] - sp)
                    obst = res if st.side == "long" else sup
                    room = abs(obst[0] - c[t]) / risk_c if obst and risk_c > 0 else np.nan
                    if skip and np.isfinite(room) and room < SKIP_R:
                        continue
                    tr = None if kind == "trail" else 2.0
                    ts = 15 if kind == "time15" else 20 if kind == "time20" else None
                    out = sim(o, h, l, c, a, i, st.side, sp, tr, bt["max_hold_days"], slip,
                              trail=kind == "trail", time_stop=ts)
                    if out is None:
                        continue                                   # opened beyond the stop: no trade
                    ex, xp, reason, entry = out
                    next_free = ex + 1
                    if reason == "data_end" and market_last is not None and dates[-1] >= market_last:
                        continue                                   # still open today
                    qty = position_size(entry, sp, s)
                    if qty <= 0:
                        continue
                    gross, cost = trade_pnl(st.side, entry, xp, qty, s["costs"])
                    net = gross - cost
                    rows.append({"stop": kind, "skip": skip, "setup": st.id, "side": st.side, "symbol": sym,
                                 "entry_date": pd.Timestamp(dates[i]).date(),
                                 "exit_date": pd.Timestamp(dates[ex]).date(),
                                 "r": net / (abs(entry - sp) * qty), "net_pnl": net,
                                 "stop_atr": abs(entry - sp) / a[t], "days": ex - i + 1, "reason": reason,
                                 "capped": qty * entry >= s.max_position_value * 0.999,
                                 "turnover_cr": float(d["turnover_avg_cr"].iat[t]) if "turnover_avg_cr" in d else 0.0})
    return rows


def stats(t, s):
    if t.empty:
        return {"trades": 0}
    t = t.sort_values("exit_date")
    _, pf = portfolio_curve(t.assign(exit_reason="target"), s)
    return {"trades": len(t), "avg_r": t.r.mean(), "se_r": t.r.std() / np.sqrt(len(t)),
            "win_pct": (t.r > 0).mean() * 100, "avg_pnl": t.net_pnl.mean(),
            "avg_stop_atr": t.stop_atr.median(), "avg_days": t.days.mean(), "capped_pct": t.capped.mean() * 100,
            "max_dd_r": max_drawdown_r(t.r), "acct_dd_pct": pf["max_dd_pct"],
            "acct_ret_pct_yr": pf.get("avg_return_pct_per_year", np.nan)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db")
    ap.add_argument("--out")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--cut", default="2023-11-17")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = load_settings()
    out = Path(a.out or s.path("db_path").parent / "research" / "round3")
    out.mkdir(parents=True, exist_ok=True)
    store = Store(a.db or s.path("db_path"), read_only=True)
    t0 = time.time()
    funds = store.fund_symbols()
    syms = [x for x in (a.symbols or backtest_symbols(s, store)) if x not in funds]
    bidx = store.index_prices(s["benchmark"]["index_name"])
    bench = bidx.set_index("date")["close"] if not bidx.empty else None
    fno = store.fno_symbols()
    last = store.last_price_date()
    market_last = np.datetime64(pd.Timestamp(last)) if last is not None else None
    top = top_turnover_days(store, s) if s["backtest"]["universe"] == "top_turnover" else None
    if top is not None:
        syms = [x for x in syms if x in top]
    rows = []
    for k in range(0, len(syms), 100):
        chunk = syms[k:k + 100]
        px = store.adjusted_prices(chunk, series=s["universe"]["series"])
        for sym, g in px.groupby("symbol"):
            if len(g) < s["scanner"]["min_history_days"]:
                continue
            try:
                rows += run_symbol(sym, g, s, bench, fno, top.get(sym) if top is not None else None, market_last)
            except Exception as e:  # noqa: BLE001
                log.warning("%s failed: %s", sym, e)
        log.info("%d/%d symbols, %d rows, %.0fs", min(k + 100, len(syms)), len(syms), len(rows), time.time() - t0)
    store.close()
    df = pd.DataFrame(rows)
    df.to_csv(out / "trades.csv.gz", index=False)
    df["per"] = np.where(pd.to_datetime(df.entry_date) < pd.Timestamp(a.cut), "IS", "OOS")
    tab = []
    groups = [(g, df[df.setup == g]) for g in sorted(df.setup.unique())]
    groups += [("ALL_LONG", df[df.side == "long"]), ("ALL_SHORT", df[df.side == "short"])]
    for name, g in groups:
        for (kind, skip, per), x in g.groupby(["stop", "skip", "per"]):
            tab.append({"group": name, "stop": kind, "skip": skip, "per": per, **stats(x, s)})
    tab = pd.DataFrame(tab)
    tab.to_csv(out / "results.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    cols = ["trades", "avg_r", "se_r", "win_pct", "avg_pnl", "avg_stop_atr", "avg_days", "capped_pct", "acct_dd_pct",
            "acct_ret_pct_yr"]
    txt = ""
    for name in ("ALL_LONG", "ALL_SHORT"):
        p = tab[tab.group == name].set_index(["stop", "skip", "per"])[cols].unstack("per")
        txt += f"\n{name}\n" + p.round(3).to_string() + "\n"
    lv = tab[tab.group.str.startswith("L_")]
    piv = lv.pivot_table(index="group", columns=["stop", "skip", "per"], values="avg_r", aggfunc="first")
    oos = piv.xs("OOS", axis=1, level="per")
    txt += "\nLong setups, OOS avg R (rows: setup; columns: stop, skip)\n" + oos.round(3).to_string() + "\n"
    best = oos.idxmax(axis=1)
    txt += "\nBest OOS variant per long setup:\n" + best.astype(str).to_string() + "\n"
    (out / "summary.txt").write_text(txt)
    print(f"done in {time.time() - t0:.0f}s; results in {out}\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
