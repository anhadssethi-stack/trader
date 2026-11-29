"""Sector rotation: which sectors are getting stronger relative to the Nifty 500.

Everything is a plain formula on closing prices, and each step is shown in the app:

- Sector index: an equal-weighted average of its stocks' daily returns, compounded.
  Equal weight, so one giant company doesn't stand in for the whole sector. A daily
  move bigger than `max_daily_move_pct` is left out as a probable bad tick.
- Return over n days, and relative strength (RS) = sector return minus benchmark
  return over the same n days, in percentage points.
- RS momentum = RS over `rank_by` days today minus the same RS `momentum_days` ago.
  Positive means the sector's lead is growing (or its lag is shrinking).
- Quadrant (the idea behind a relative-rotation graph):
    Leading   = RS > 0 and RS momentum > 0
    Weakening = RS > 0 and RS momentum <= 0
    Lagging   = RS <= 0 and RS momentum <= 0
    Improving = RS <= 0 and RS momentum > 0
  "Rising" sectors are Leading or Improving.
- Breadth = % of the sector's stocks closing above their 50 and 200 DMA, today and
  `momentum_days` ago.
- Sectors are ranked by RS over `rank_by` days. Nothing is blended into a score.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

QUADRANTS = ("Leading", "Improving", "Weakening", "Lagging")


def quadrant(rs: float | None, mom: float | None) -> str | None:
    if rs is None or mom is None or rs != rs or mom != mom:
        return None
    if rs > 0:
        return "Leading" if mom > 0 else "Weakening"
    return "Improving" if mom > 0 else "Lagging"


@dataclass
class SectorView:
    table: pd.DataFrame        # one row per sector, ranked
    index: pd.DataFrame        # date x sector: equal-weight sector index (starts at 100)
    rs_hist: pd.DataFrame      # date x sector: RS over rank_by days, through time
    members: pd.DataFrame      # one row per stock: sector, returns, RS, above-DMA flags
    bench: pd.Series           # benchmark close
    as_of: pd.Timestamp | None


def _ret(s: pd.DataFrame | pd.Series, n: int):
    return (s / s.shift(n) - 1) * 100


def sector_index(closes: pd.DataFrame, sectors: pd.Series, max_move_pct: float) -> pd.DataFrame:
    """closes: date x symbol. sectors: symbol -> sector. Returns date x sector (base 100)."""
    r = closes.pct_change(fill_method=None)
    r = r.where(r.abs() * 100 <= max_move_pct)
    out = {}
    for sec, syms in sectors.groupby(sectors).groups.items():
        cols = [s for s in syms if s in r.columns]
        if not cols:
            continue
        avg = r[cols].mean(axis=1, skipna=True).fillna(0.0)
        out[sec] = 100 * (1 + avg).cumprod()
    idx = pd.DataFrame(out, index=closes.index)
    return idx.iloc[1:] if len(idx) else idx


def compute(closes: pd.DataFrame, sectors: pd.Series, bench: pd.Series, cfg: dict) -> SectorView:
    """closes: date x symbol (adjusted closes). sectors: symbol -> sector name.
    bench: benchmark close by date."""
    closes = closes.sort_index()
    sectors = sectors[sectors.index.isin(closes.columns)].dropna()
    sectors = sectors[sectors.astype(str).str.strip() != ""]
    counts = sectors.value_counts()
    keep = counts[counts >= cfg["min_members"]].index
    sectors = sectors[sectors.isin(keep)]
    closes = closes[sectors.index]
    bench = bench.reindex(closes.index).ffill()
    n_rank, n_mom = cfg["rank_by"], cfg["momentum_days"]
    wins = list(cfg["return_windows"])
    if not len(closes) or not len(sectors):
        empty = pd.DataFrame()
        return SectorView(empty, empty, empty, empty, bench, None)

    idx = sector_index(closes, sectors, cfg["max_daily_move_pct"])
    b = bench.reindex(idx.index)
    rs_hist = _ret(idx, n_rank).sub(_ret(b, n_rank), axis=0)

    # member-level numbers (also used for breadth and "strongest stocks")
    m = pd.DataFrame({"sector": sectors})
    last = closes.ffill().iloc[-1]
    m["close"] = last
    for n in wins:
        r = _ret(closes, n).iloc[-1]
        m[f"ret_{n}"] = r
        m[f"rs_{n}"] = r - float(_ret(bench, n).iloc[-1])
    for n in cfg["breadth_dma"]:
        dma = closes.rolling(n, min_periods=n).mean()
        above = (closes > dma).where(dma.notna())
        m[f"above_{n}"] = above.iloc[-1]
        m[f"above_{n}_then"] = above.iloc[-1 - n_mom] if len(above) > n_mom else np.nan
    hi = closes.rolling(min(250, len(closes)), min_periods=20).max().iloc[-1]
    m["from_high_pct"] = (last / hi - 1) * 100

    rows = []
    for sec, g in m.groupby("sector"):
        s_idx = idx[sec]
        row = {"sector": sec, "stocks": len(g)}
        for n in wins:
            row[f"ret_{n}"] = float(_ret(s_idx, n).iloc[-1]) if len(s_idx) > n else np.nan
            row[f"rs_{n}"] = row[f"ret_{n}"] - float(_ret(b, n).iloc[-1]) if len(s_idx) > n else np.nan
        rs_now = rs_hist[sec].iloc[-1]
        rs_then = rs_hist[sec].iloc[-1 - n_mom] if len(rs_hist) > n_mom else np.nan
        row["rs_rank_now"] = rs_now
        row["rs_rank_then"] = rs_then
        row["rs_momentum"] = rs_now - rs_then
        for n in cfg["breadth_dma"]:
            row[f"breadth_{n}"] = float(g[f"above_{n}"].mean() * 100) if g[f"above_{n}"].notna().any() else np.nan
            row[f"breadth_{n}_then"] = (float(g[f"above_{n}_then"].mean() * 100)
                                        if g[f"above_{n}_then"].notna().any() else np.nan)
        row["quadrant"] = quadrant(rs_now, row["rs_momentum"])
        # yesterday's quadrant, so a daily alert can say when a sector changes quadrant
        if len(rs_hist) > n_mom + 1:
            rp = rs_hist[sec].iloc[-2]
            row["quadrant_prev"] = quadrant(rp, rp - rs_hist[sec].iloc[-2 - n_mom])
        else:
            row["quadrant_prev"] = None
        rows.append(row)
    t = pd.DataFrame(rows)
    t = t.sort_values("rs_rank_now", ascending=False, na_position="last").reset_index(drop=True)
    t["rank"] = np.arange(1, len(t) + 1)
    # rank a month ago, so the table can show who moved up
    then = t[["sector", "rs_rank_then"]].sort_values("rs_rank_then", ascending=False, na_position="last")
    then["rank_then"] = np.arange(1, len(then) + 1)
    t = t.merge(then[["sector", "rank_then"]], on="sector", how="left")
    t["rank_change"] = t["rank_then"] - t["rank"]          # positive = moved up
    t["rising"] = t["quadrant"].isin(["Leading", "Improving"])
    return SectorView(t, idx, rs_hist, m.reset_index(names="symbol"), bench, closes.index[-1])


def reasons(row: pd.Series | dict, cfg: dict) -> list[str]:
    """Plain-English lines explaining a sector's place in the table."""
    n, k = cfg["rank_by"], cfg["momentum_days"]
    rs, then, mom = row["rs_rank_now"], row["rs_rank_then"], row["rs_momentum"]
    out = [f"Relative strength over {n} days: {rs:+.1f} pts vs the benchmark "
           f"({'ahead' if rs > 0 else 'behind'}).",
           f"{k} days ago it was {then:+.1f} pts, so RS momentum is {mom:+.1f} pts "
           f"({'gaining' if mom > 0 else 'losing'} ground) → {row['quadrant']}."]
    b = [x for x in cfg["breadth_dma"]]
    parts = []
    for d in b:
        now, was = row.get(f"breadth_{d}"), row.get(f"breadth_{d}_then")
        if now == now and now is not None:
            parts.append(f"{now:.0f}% of its stocks are above their {d} DMA"
                         + (f" (was {was:.0f}%)" if was == was and was is not None else ""))
    if parts:
        out.append("Breadth: " + "; ".join(parts) + ".")
    rc = row.get("rank_change")
    if rc == rc and rc is not None and rc != 0:
        out.append(f"Rank {int(row['rank'])}, {'up' if rc > 0 else 'down'} {abs(int(rc))} from {k} days ago.")
    return out


def strongest_stocks(view: SectorView, sector: str, cfg: dict, n: int | None = None) -> pd.DataFrame:
    """Stocks in the sector ranked by RS over `rank_by` days, keeping only those above
    their shortest breadth DMA (a strong stock in a downtrend is usually a bounce)."""
    m = view.members
    if m.empty:
        return m
    d0 = min(cfg["breadth_dma"])
    g = m[(m["sector"] == sector)]
    g = g[g[f"above_{d0}"] == True]  # noqa: E712 - NaN must not count as True
    return g.sort_values(f"rs_{cfg['rank_by']}", ascending=False).head(n or cfg["top_stocks"])


def load_view(settings, store, symbols: list[str] | None = None) -> SectorView:
    """Build the sector view from the store: universe sectors, adjusted closes, benchmark."""
    cfg = settings["sectors"]
    uni = store.universe().drop_duplicates("symbol")
    sec = uni.set_index("symbol")["industry"]
    if symbols is not None:
        sec = sec[sec.index.isin(symbols)]
    last = store.last_price_date()
    if last is None or sec.empty:
        return compute(pd.DataFrame(), sec, pd.Series(dtype=float), cfg)
    start = (pd.Timestamp(last) - pd.tseries.offsets.BDay(int(cfg["lookback_days"] * 1.05) + 5)).date()
    px = store.adjusted_prices(sec.index.tolist(), start=start, series=settings["universe"]["series"])
    if px.empty:
        return compute(pd.DataFrame(), sec, pd.Series(dtype=float), cfg)
    closes = px.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
    closes.index = pd.to_datetime(closes.index)
    b = store.index_prices(settings["benchmark"]["index_name"])
    bench = b.set_index("date")["close"] if not b.empty else pd.Series(np.nan, index=closes.index)
    return compute(closes, sec, bench, cfg)
