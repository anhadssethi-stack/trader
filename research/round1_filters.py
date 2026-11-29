"""Research round 1: can a wider stop and a few simple filters make the setups better?

Read-only: opens the database with read_only=True and writes nothing to it. Results go
to data/research/round1/ (CSV + a Markdown summary).

What is tested, per setup, in-sample (first 70% of the period) and out-of-sample
(last 30%, the same cut date for every variant):

  base2   today's rules: stop 2×ATR, target 2R
  base3   stop 3×ATR, target 2R (the earlier lead)
  then on top of base3, each filter alone and combined:
  mkt     market regime: longs only when the Nifty 500 closed above its 200-day average
          on the signal day; shorts only when it closed below
  sector  the stock's sector was Leading or Improving vs the Nifty 500 on the signal day
          (shorts: Lagging or Weakening). Same formula as the Sectors page, computed day
          by day with prices up to that day.
  funda   no fundamental red flag that was public on the signal day (loss in 2+ of the
          last 4 quarters, latest quarter profit down 30%+ vs a year ago, 3-year sales
          shrinking, promoter stake down 2+ points over 4 quarters). Results are assumed
          public 60 days after a quarter ends, 90 days after a year ends, and
          shareholding 21 days after a quarter ends.
  smart   promoters or FIIs raised their stake by 0.5+ points in the latest quarter
          that was public on the signal day

Overfitting guard: every threshold above is the one already in settings.yaml or fixed
before looking at results; nothing is tuned here. A filter only counts as "helping" if
it improves the out-of-sample average R, across most setups, with enough trades.
The funda/smart filters can only be judged on trades where that data existed on the
signal day, so they are compared against base3 on that same subset.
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

from nse_research.backtest.engine import run_backtest  # noqa: E402
from nse_research.backtest.stats import closed, max_drawdown_r, portfolio_curve  # noqa: E402
from nse_research.data.store import Store  # noqa: E402
from nse_research.sectors.rotation import sector_index  # noqa: E402
from nse_research.settings import load_settings  # noqa: E402

log = logging.getLogger("round1")

QTR_LAG, YEAR_LAG, SHP_LAG = 60, 90, 21


# ---------------------------------------------------------------- feature builders
def market_regime(store: Store, settings) -> pd.DataFrame:
    b = store.index_prices(settings["benchmark"]["index_name"])
    if b.empty:
        return pd.DataFrame(columns=["date", "mkt_up"])
    s = b.set_index("date")["close"].sort_index()
    dma = s.rolling(200, min_periods=200).mean()
    out = pd.DataFrame({"date": s.index, "mkt_up": (s > dma).where(dma.notna()).values})
    return out


def sector_quadrants(store: Store, settings) -> tuple[pd.DataFrame, pd.Series]:
    """date x sector quadrant label, and symbol -> sector."""
    cfg = settings["sectors"]
    uni = store.universe()
    sectors = uni.set_index("symbol")["industry"].dropna()
    sectors = sectors[sectors.astype(str).str.strip() != ""]
    counts = sectors.value_counts()
    sectors = sectors[sectors.isin(counts[counts >= cfg["min_members"]].index)]
    px = store.adjusted_prices(list(sectors.index), series=settings["universe"]["series"])
    closes = px.pivot_table(index="date", columns="symbol", values="close").sort_index()
    idx = sector_index(closes, sectors[sectors.index.isin(closes.columns)], cfg["max_daily_move_pct"])
    b = store.index_prices(settings["benchmark"]["index_name"]).set_index("date")["close"]
    b = b.reindex(idx.index).ffill()
    n, m = cfg["rank_by"], cfg["momentum_days"]
    rs = (idx / idx.shift(n) - 1).mul(100).sub((b / b.shift(n) - 1) * 100, axis=0)
    mom = rs - rs.shift(m)
    lab = pd.DataFrame(np.where(rs > 0, np.where(mom > 0, "Leading", "Weakening"),
                                np.where(mom > 0, "Improving", "Lagging")), index=rs.index, columns=rs.columns)
    lab = lab.where(rs.notna() & mom.notna())
    return lab, sectors


def fundamental_flags(store: Store, settings) -> pd.DataFrame:
    """Point-in-time events: (symbol, public_date, red_flags) — the number of red flags
    that would have shown from that date on."""
    st = store.q("""SELECT symbol, statement, item, period, value FROM fund_statements
                    WHERE (statement = 'quarterly' AND item IN ('net_profit'))
                       OR (statement = 'annual' AND item = 'sales')""")
    sh = store.shareholding_all()
    c = settings["fundamentals"]["flags"]
    rows = []
    if not st.empty:
        st["period"] = pd.to_datetime(st["period"])
        for sym, g in st.groupby("symbol"):
            qp = g[(g.statement == "quarterly")].drop_duplicates("period", keep="last").set_index("period")["value"].sort_index()
            sa = g[(g.statement == "annual")].drop_duplicates("period", keep="last").set_index("period")["value"].sort_index()
            # every date when something new became public
            dates = sorted({d + pd.Timedelta(days=QTR_LAG) for d in qp.index}
                           | {d + pd.Timedelta(days=YEAR_LAG) for d in sa.index})
            for pub in dates:
                q = qp[qp.index + pd.Timedelta(days=QTR_LAG) <= pub]
                a = sa[sa.index + pd.Timedelta(days=YEAR_LAG) <= pub]
                red = 0
                known = False
                if len(q) >= 4:
                    known = True
                    red += int((q.iloc[-4:] < 0).sum() >= c["loss_quarters_red"])
                if len(q) >= 5 and q.iloc[-5] > 0:
                    red += int((q.iloc[-1] / q.iloc[-5] - 1) * 100 <= -c["qtr_profit_drop_pct"])
                if len(a) >= 4:
                    known = True
                    if a.iloc[-4] > 0 and a.iloc[-1] > 0:
                        red += int(((a.iloc[-1] / a.iloc[-4]) ** (1 / 3) - 1) < 0)
                if known:
                    rows.append({"symbol": sym, "date": pub, "fin_red": red})
    fin = pd.DataFrame(rows, columns=["symbol", "date", "fin_red"])

    prow, srow = [], []
    if sh is not None and not sh.empty:
        sh = sh.copy()
        sh["quarter_end"] = pd.to_datetime(sh["quarter_end"])
        for (sym, cat), g in sh[sh.category.isin(["promoter", "fii"])].groupby(["symbol", "category"]):
            h = g.drop_duplicates("quarter_end", keep="last").set_index("quarter_end")["pct"].sort_index()
            for i, qe in enumerate(h.index):
                pub = qe + pd.Timedelta(days=SHP_LAG)
                if i >= 1 and (qe - h.index[i - 1]).days <= 100:
                    srow.append({"symbol": sym, "date": pub, "cat": cat, "chg_1q": h.iloc[i] - h.iloc[i - 1]})
                if cat == "promoter":
                    then = qe - pd.DateOffset(months=12)
                    near = h[(h.index >= then - pd.Timedelta(days=5)) & (h.index <= then + pd.Timedelta(days=5))]
                    if len(near):
                        prow.append({"symbol": sym, "date": pub,
                                     "prom_red": int(h.iloc[i] - near.iloc[-1] <= -c["promoter_change_pp"])})
    prom = pd.DataFrame(prow, columns=["symbol", "date", "prom_red"])
    smart = pd.DataFrame(srow, columns=["symbol", "date", "cat", "chg_1q"])
    if not smart.empty:
        thr = settings["smart_money"]["min_stake_change_pp"]
        smart = (smart.assign(buy=smart["chg_1q"] >= thr)
                 .groupby(["symbol", "date"])["buy"].any().reset_index().rename(columns={"buy": "smart_buy"}))
    else:
        smart = pd.DataFrame(columns=["symbol", "date", "smart_buy"])
    return fin, prom, smart


def asof_join(trades: pd.DataFrame, ev: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Attach the latest event at or before each trade's signal date (same symbol)."""
    t = trades.copy()
    t["_d"] = pd.to_datetime(t["signal_date"]).astype("datetime64[ns]")
    if ev.empty:
        for c in cols:
            t[c] = np.nan
        return t.drop(columns="_d")
    e = ev.copy()
    e["date"] = pd.to_datetime(e["date"]).astype("datetime64[ns]")
    t = t.sort_values("_d")
    e = e.sort_values("date")
    out = pd.merge_asof(t, e[["symbol", "date", *cols]], left_on="_d", right_on="date", by="symbol",
                        direction="backward", tolerance=pd.Timedelta(days=200))
    return out.drop(columns=["_d", "date"])


def annotate(trades: pd.DataFrame, store: Store, settings, feats: dict) -> pd.DataFrame:
    t = trades.copy()
    t["signal_date"] = pd.to_datetime(t["signal_date"]).astype("datetime64[ns]")
    mk = feats["mkt"].rename(columns={"date": "signal_date"})
    mk["signal_date"] = pd.to_datetime(mk["signal_date"]).astype("datetime64[ns]")
    t = t.merge(mk, on="signal_date", how="left")
    lab, sectors = feats["sector"]
    t["sector"] = t["symbol"].map(sectors)
    stacked = lab.stack().rename("quadrant").reset_index()
    stacked.columns = ["signal_date", "sector", "quadrant"]
    stacked["signal_date"] = pd.to_datetime(stacked["signal_date"]).astype("datetime64[ns]")
    t = t.merge(stacked, on=["signal_date", "sector"], how="left")
    fin, prom, smart = feats["funda"]
    t = asof_join(t, fin, ["fin_red"])
    t = asof_join(t, prom, ["prom_red"])
    t = asof_join(t, smart, ["smart_buy"])
    long = (t["side"] == "long").to_numpy()

    def flag(when_long, when_short, missing):
        v = np.where(long, np.asarray(when_long, bool), np.asarray(when_short, bool)).astype(float)
        v[np.asarray(missing, bool)] = np.nan
        return v

    mk_up = t["mkt_up"].astype("float")
    t["f_mkt"] = flag(mk_up == 1, mk_up == 0, mk_up.isna())
    t["f_sector"] = flag(t["quadrant"].isin(["Leading", "Improving"]), t["quadrant"].isin(["Lagging", "Weakening"]),
                         t["quadrant"].isna())
    known = t["fin_red"].notna() | t["prom_red"].notna()
    red = t["fin_red"].astype(float).fillna(0) + t["prom_red"].astype(float).fillna(0)
    t["f_funda"] = flag(red == 0, red > 0, ~known)
    sb = t["smart_buy"].astype("float")
    t["f_smart"] = flag(sb == 1, sb == 0, sb.isna())
    return t


# ---------------------------------------------------------------- statistics
def stats(t: pd.DataFrame, settings) -> dict:
    t = closed(t)
    n = len(t)
    if n == 0:
        return {"trades": 0}
    t = t.sort_values("exit_date")
    r = t["r"]
    _, pf = portfolio_curve(t, settings)
    return {"trades": n, "avg_r": r.mean(), "se_r": r.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan,
            "hit_pct": (r > 0).mean() * 100, "target_pct": (t["exit_reason"] == "target").mean() * 100,
            "max_dd_r": max_drawdown_r(r), "acct_dd_pct": pf["max_dd_pct"],
            "acct_ret_pct_yr": pf.get("avg_return_pct_per_year")}


def variants(t: pd.DataFrame) -> dict[str, pd.Series]:
    """Boolean masks over base3 trades. NaN filter values (no data) count as False here;
    for funda/smart the comparison baseline is restricted to rows with data."""
    f = {k: t[f"f_{k}"] == 1 for k in ("mkt", "sector", "funda", "smart")}
    return {
        "base3": pd.Series(True, index=t.index),
        "+mkt": f["mkt"],
        "+sector": f["sector"],
        "+mkt+sector": f["mkt"] & f["sector"],
        "+funda": f["funda"],
        "+smart": f["smart"],
        "+mkt+sector+funda": f["mkt"] & f["sector"] & f["funda"],
        "+all4": f["mkt"] & f["sector"] & f["funda"] & f["smart"],
    }


def build_table(base2: pd.DataFrame, base3: pd.DataFrame, cut: pd.Timestamp, settings) -> pd.DataFrame:
    rows = []
    groups = {**{s: (base2[base2.setup == s], base3[base3.setup == s]) for s in sorted(base3.setup.unique())},
              "ALL_LONG": (base2[base2.side == "long"], base3[base3.side == "long"]),
              "ALL_SHORT": (base2[base2.side == "short"], base3[base3.side == "short"])}
    for g, (b2, b3) in groups.items():
        side = "long" if g == "ALL_LONG" else ("short" if g == "ALL_SHORT" else
                                                (b3["side"].iloc[0] if len(b3) else ""))
        for period, sel2, sel3 in (("IS", pd.to_datetime(b2.entry_date) < cut, pd.to_datetime(b3.entry_date) < cut),
                                   ("OOS", pd.to_datetime(b2.entry_date) >= cut, pd.to_datetime(b3.entry_date) >= cut)):
            rows.append({"group": g, "side": side, "period": period, "variant": "base2", "subset": "all",
                         **stats(b2[sel2], settings)})
            p3 = b3[sel3]
            for name, mask in variants(p3).items():
                rows.append({"group": g, "side": side, "period": period, "variant": name, "subset": "all",
                             **stats(p3[mask], settings)})
            # like-for-like baselines where the data-limited filters could be checked
            for k in ("funda", "smart"):
                has = p3[f"f_{k}"].notna()
                rows.append({"group": g, "side": side, "period": period, "variant": f"base3|has_{k}",
                             "subset": f"has_{k}", **stats(p3[has], settings)})
                rows.append({"group": g, "side": side, "period": period, "variant": f"+{k}|has_{k}",
                             "subset": f"has_{k}", **stats(p3[has & (p3[f'f_{k}'] == 1)], settings)})
                rows.append({"group": g, "side": side, "period": period, "variant": f"not_{k}|has_{k}",
                             "subset": f"has_{k}", **stats(p3[has & (p3[f'f_{k}'] == 0)], settings)})
    return pd.DataFrame(rows)


def coverage(t: pd.DataFrame) -> pd.DataFrame:
    c = closed(t)
    d = pd.to_datetime(c["entry_date"])
    out = {}
    for k in ("mkt", "sector", "funda", "smart"):
        has = c[f"f_{k}"].notna()
        out[k] = {"share_with_data_pct": has.mean() * 100,
                  "first_date_with_data": str(d[has].min().date()) if has.any() else None,
                  "pass_pct_when_data": (c.loc[has, f"f_{k}"] == 1).mean() * 100 if has.any() else np.nan}
    return pd.DataFrame(out).T


def _md(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown()
    except ImportError:            # `tabulate` is optional
        return df.to_string()


def markdown(tab: pd.DataFrame, cov: pd.DataFrame, cut, meta: dict) -> str:
    lines = [f"# Research round 1\n", f"Data {meta['data_first']} to {meta['data_last']}, "
             f"{meta['symbols_tested']} stocks. Out-of-sample = entries from {cut.date()} on.\n",
             "## Data coverage of each filter (share of base3 trades)\n", _md(cov.round(1)), "\n"]
    for g in tab["group"].unique():
        sub = tab[(tab.group == g) & (tab.subset == "all")]
        piv = sub.pivot_table(index="variant", columns="period",
                              values=["trades", "avg_r", "hit_pct", "max_dd_r", "acct_dd_pct"], aggfunc="first")
        order = [v for v in ["base2", "base3", "+mkt", "+sector", "+mkt+sector", "+funda", "+smart",
                             "+mkt+sector+funda", "+all4"] if v in piv.index]
        piv = piv.reindex(order)
        lines += [f"## {g}\n", _md(piv.round(3)), "\n"]
        lk = tab[(tab.group == g) & (tab.subset != "all")]
        if len(lk):
            p2 = lk.pivot_table(index="variant", columns="period", values=["trades", "avg_r", "hit_pct"],
                                aggfunc="first")
            lines += ["Like-for-like (only trades where the data existed):\n", _md(p2.round(3)), "\n"]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--symbols", nargs="*")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = load_settings()
    out = Path(a.out or s.path("db_path").parent / "research" / "round1")
    out.mkdir(parents=True, exist_ok=True)
    store = Store(a.db or s.path("db_path"), read_only=True)
    t0 = time.time()
    one = {"walk_forward": {"stop_atr_grid": [2.0], "target_r_grid": [2.0]}}  # grid not needed here
    s2 = load_settings(overrides={"backtest": {"stop_atr": 2.0, "target_r": 2.0, **one}})
    s3 = load_settings(overrides={"backtest": {"stop_atr": 3.0, "target_r": 2.0, **one}})
    log.info("backtest with 2×ATR stop")
    b2, _, meta = run_backtest(s2, store, symbols=a.symbols)
    log.info("backtest with 3×ATR stop (%.0fs so far)", time.time() - t0)
    b3, _, _ = run_backtest(s3, store, symbols=a.symbols)
    log.info("building filters (%.0fs so far)", time.time() - t0)
    feats = {"mkt": market_regime(store, s), "sector": sector_quadrants(store, s),
             "funda": fundamental_flags(store, s)}
    b3 = annotate(b3, store, s, feats)
    b2 = annotate(b2, store, s, feats)
    d = pd.to_datetime(closed(b2)["entry_date"])
    cut = d.min() + (d.max() - d.min()) * (1 - s["backtest"]["oos_fraction"])
    tab = build_table(closed(b2), closed(b3), cut, s)
    cov = coverage(b3)
    tab.to_csv(out / "results.csv", index=False)
    cov.to_csv(out / "coverage.csv")
    b3.to_parquet(out / "trades_3atr.parquet") if _has_parquet() else b3.to_csv(out / "trades_3atr.csv", index=False)
    (out / "summary.md").write_text(markdown(tab, cov, cut, meta))
    store.close()
    print(f"done in {time.time() - t0:.0f}s; results in {out}")
    print((out / "summary.md").read_text())
    return 0


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
