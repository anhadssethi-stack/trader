"""Research round 2: targets at support/resistance instead of fixed R multiples.

Read-only: opens the database with read_only=True and writes nothing to it. Results go
to data/research/round2/.

All variants use the current default stop (3 × ATR) and the same entries (next day's open
after the signal). Support/resistance on the signal day is found exactly as the scanner
does it (indicators/levels.py: swing pivots over the last sr_lookback_days bars, merged
within sr_cluster_atr ATRs), using only bars up to the signal day. "Room" = distance from
the signal-day close to the nearest resistance (support for shorts) in units of the risk.

  fixed_2R      today's backtest: one target at 2R
  plan_rule     what the trade plans do now: target = nearest resistance if it is 1.5R to 3R
                away, else 2R; skip the trade if the nearest resistance is under 1R away
  res_target    target = nearest resistance; skip if it is under 1.5R away;
                no resistance overhead (e.g. at a new high) → 2R
  res_skip_only fixed 2R target, but skip the trade if the nearest resistance is under 1.5R
                (separates the effect of the skip rule from the effect of the target)
  res_split     half the position at the nearest resistance, half at the next one up
                (fallbacks 2R / 3R); skip if the nearest is under 1.5R away. The stop stays put.

Overfitting guard: thresholds (1.5R, 1R, 2R, 3R) are the ones already in settings.yaml;
nothing is tuned. Judge on out-of-sample (the same cut date as round 1: last 30% of the period).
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
                                          simulate, top_turnover_days, trade_pnl)
from nse_research.backtest.setups import SETUPS, setup_signals  # noqa: E402
from nse_research.backtest.stats import max_drawdown_r, portfolio_curve  # noqa: E402
from nse_research.data.store import Store  # noqa: E402
from nse_research.indicators.core import add_indicators  # noqa: E402
from nse_research.indicators.levels import find_levels  # noqa: E402
from nse_research.settings import load_settings  # noqa: E402

log = logging.getLogger("round2")
VARIANTS = ["fixed_2R", "plan_rule", "res_target", "res_skip_only", "res_split"]


def levels_at(d: pd.DataFrame, t: int, cfg: dict, atr: float) -> tuple[list[float], list[float]]:
    """Resistances above / supports below the close of bar t (nearest first), using bars ≤ t."""
    lo = max(0, t + 1 - cfg["sr_lookback_days"])
    lv = find_levels(d.iloc[lo:t + 1], cfg["pivot_window"], cfg["sr_lookback_days"], cfg["sr_cluster_atr"], atr)
    c = float(d["close"].iat[t])
    res = sorted(x.price for x in lv if x.price >= c)
    sup = sorted((x.price for x in lv if x.price < c), reverse=True)
    return res, sup


def plan_targets(variant: str, side: str, close: float, risk_c: float, obst: list[float], tp: dict):
    """Target prices (one or two legs) for a variant, or None to skip the trade.
    risk_c = stop distance from the signal-day close (the plan's basis)."""
    sgn = 1 if side == "long" else -1
    room = abs(obst[0] - close) / risk_c if obst else None
    r_px = lambda r: close + sgn * r * risk_c  # noqa: E731
    if variant == "fixed_2R":
        return [r_px(2.0)]
    if variant == "plan_rule":
        if room is not None and room < tp["min_room_r"]:
            return None
        if room is not None and tp["min_rr"] <= room < tp["t2_r"]:
            return [obst[0]]
        return [r_px(tp["t1_r"])]
    if room is not None and room < tp["min_rr"]:
        return None
    if variant == "res_skip_only":
        return [r_px(2.0)]
    if variant == "res_target":
        return [obst[0]] if obst else [r_px(2.0)]
    if variant == "res_split":
        t1 = obst[0] if obst else r_px(2.0)
        t2 = obst[1] if len(obst) > 1 else max(r_px(3.0), t1) if side == "long" else min(r_px(3.0), t1)
        return [t1, t2]
    raise ValueError(variant)


def run_symbol(sym, px, s, bench, fno, top, market_last):
    cfg, bt, tp = s["scanner"], s["backtest"], s["trade_plan"]
    d = add_indicators(px.sort_values("date").reset_index(drop=True), cfg, bench)
    if len(d) < 2:
        return []
    sig = setup_signals(d, cfg, SETUPS)
    elig = _eligible(d, bt, cfg, top).to_numpy()
    o, h, l, c = (d[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    atr = d["atr"].to_numpy(float)
    dates = pd.to_datetime(d["date"]).to_numpy()
    slip = bt["slippage_bps"] / 1e4
    k = bt["stop_atr"]
    cache: dict[int, tuple] = {}
    rows = []
    for st in SETUPS:
        if st.needs_fno and sym not in fno:
            continue
        fire = np.where(sig[st.id].to_numpy() & elig)[0]
        for var in VARIANTS:
            next_free = 0
            for t in fire:
                i = t + 1
                if i >= len(d) or (bt["one_trade_per_symbol"] and i < next_free):
                    continue
                if t not in cache:
                    cache[t] = levels_at(d, t, cfg, atr[t])
                res, sup = cache[t]
                obst = res if st.side == "long" else sup
                tg = plan_targets(var, st.side, c[t], k * atr[t], obst, tp)
                if tg is None:
                    continue
                sgn = 1 if st.side == "long" else -1
                entry = o[i] * (1 + sgn * slip)
                risk = k * atr[t]
                legs = []
                for px_t in tg:
                    tr = (px_t - entry) * sgn / risk
                    tr = max(tr, 0.05)            # opened beyond the target: take (almost) the open
                    legs.append(simulate(o, h, l, c, i, st.side, atr[t], k, tr, bt["max_hold_days"], slip))
                exit_idx = max(g.exit_idx for g in legs)
                next_free = exit_idx + 1
                reason = legs[0].reason
                if any(g.reason == "data_end" for g in legs) and market_last is not None and dates[-1] >= market_last:
                    reason = "open"
                if reason == "open":
                    continue
                qty = position_size(legs[0].entry, legs[0].stop, s)
                nets = []
                for g in legs:
                    q = qty / len(legs)
                    gross, cost = trade_pnl(st.side, g.entry, g.exit_price, max(int(round(q)), 1), s["costs"])
                    nets.append((gross - cost) / (abs(g.entry - g.stop) * max(int(round(q)), 1)))
                room = abs(obst[0] - c[t]) / risk if obst else np.nan
                rows.append({"variant": var, "setup": st.id, "side": st.side, "symbol": sym,
                             "entry_date": pd.Timestamp(dates[i]).date(),
                             "exit_date": pd.Timestamp(dates[exit_idx]).date(),
                             "r": float(np.mean(nets)), "target_r": float(np.mean([(p - c[t]) * sgn / risk for p in tg])),
                             "room_r": room, "has_level": bool(obst), "reason": reason,
                             "hit": any(g.reason == "target" for g in legs),
                             "net_pnl": float(np.mean(nets)) * abs(legs[0].entry - legs[0].stop) * qty,
                             "turnover_cr": float(d["turnover_avg_cr"].iat[t]) if "turnover_avg_cr" in d else 0.0})
    return rows


def stats(t: pd.DataFrame, s) -> dict:
    if t.empty:
        return {"trades": 0}
    t = t.sort_values("exit_date")
    _, pf = portfolio_curve(t.assign(exit_reason="target"), s)
    return {"trades": len(t), "avg_r": t.r.mean(), "se": t.r.std() / np.sqrt(len(t)),
            "win_pct": (t.r > 0).mean() * 100, "target_hit_pct": t.hit.mean() * 100,
            "avg_target_r": t.target_r.mean(), "max_dd_r": max_drawdown_r(t.r), "acct_dd_pct": pf["max_dd_pct"],
            "total_r": t.r.sum()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db")
    ap.add_argument("--out")
    ap.add_argument("--symbols", nargs="*")
    ap.add_argument("--cut", default="2023-11-17", help="out-of-sample from this entry date (round 1's cut)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = load_settings()
    out = Path(a.out or s.path("db_path").parent / "research" / "round2")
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
    cut = pd.Timestamp(a.cut)
    df["per"] = np.where(pd.to_datetime(df.entry_date) < cut, "IS", "OOS")
    tab = []
    groups = [(g, df[df.setup == g]) for g in sorted(df.setup.unique())]
    groups += [("ALL_LONG", df[df.side == "long"]), ("ALL_SHORT", df[df.side == "short"])]
    for name, g in groups:
        for (var, per), x in g.groupby(["variant", "per"]):
            tab.append({"group": name, "variant": var, "per": per, **stats(x, s)})
    tab = pd.DataFrame(tab)
    tab.to_csv(out / "results.csv", index=False)
    piv = tab.pivot_table(index=["group", "variant"], columns="per",
                          values=["trades", "avg_r", "win_pct", "target_hit_pct", "avg_target_r", "acct_dd_pct"],
                          aggfunc="first")
    pd.set_option("display.width", 250)
    txt = piv.round(3).to_string()
    lv = df[(df.variant == "fixed_2R") & (df.side == "long")]
    room = pd.cut(lv.room_r, [0, 1, 1.5, 2, 3, 5, np.inf], right=False)
    rtab = lv.groupby([room.astype(str).where(lv.has_level, "no level overhead"), "per"]).r.agg(["size", "mean"]).unstack()
    txt += "\n\nLongs, fixed 2R target, by room to the nearest resistance (avg R):\n" + rtab.round(3).to_string()
    (out / "summary.txt").write_text(txt)
    print(f"done in {time.time() - t0:.0f}s; results in {out}\n")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
