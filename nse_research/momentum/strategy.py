"""Monthly momentum portfolio (research round 4): the rule, the list, and a forward simulation.

The rule (all numbers from settings.yaml → momentum, nothing hard-coded):
- On the last trading day of each month, rank the eligible stocks by their 12-month return
  ignoring the latest month ("12-1 momentum": close 21 trading days ago ÷ close 252 days ago − 1).
- Eligible that day: in the top `universe_top_n` stocks by 20-day average turnover (a point-in-time
  stand-in for the Nifty 500, the same as the backtest), close above the 200 DMA, and the backtest's
  liquidity filters (min price, min 20-day turnover, min ATR %). ETFs and funds are left out.
- Hold the top `top_n` from the next trading day's open, one equal slot each, until the next month-end.
  No stop. With `keep_while_rank` set, a holding is kept while it is still in the top N of that rank.

Simulation (the paper tracker and the past record use the same code as research/round4_ranking.py):
- Sells at the rebalance day's open (its close if the open is missing), buys at the open, with the
  backtest's slippage against you; brokerage and taxes from settings → costs (cash delivery).
- Each slot is a fixed rupee amount (no compounding); a stock with no open price that day is skipped
  and the slot stays in cash for the month. A stock whose data ends (delisted, suspended) is sold at its
  last close.
- Open positions are valued at the latest close net of the costs of selling them, so the value shown
  is what you'd have if you sold today.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..backtest.engine import trade_pnl
from ..indicators.core import atr as atr_fn

# What research round 4 found (29 Nov 2026, research/round4_ranking.py), shown on the page next to the
# warning. These are results, not settings: change them only by re-running the research.
RESEARCH = {"is_period": "Feb 2017 to Nov 2023", "oos_period": "Nov 2023 to Nov 2026",
            "is_ret": 52.8, "is_dd": 42.0, "oos_ret": 28.7, "oos_dd": 31.0,
            "n500_is_ret": 19.3, "n500_is_dd": 38.0, "n500_oos_ret": 11.9, "n500_oos_dd": 19.0}


def params(settings) -> dict:
    """The momentum settings with the nulls filled in from the rest of settings."""
    m = dict(settings.get("momentum") or {})
    p, bt = settings["profile"], settings["backtest"]
    top_n = int(m.get("top_n") or 10)
    cap = float(m.get("capital") or p["capital"])
    slot_pct = float(m.get("slot_pct") or 100.0 / top_n)
    slot_pct = min(slot_pct, float(p["max_position_pct"]))
    return {"top_n": top_n, "lookback_days": int(m.get("lookback_days") or 252),
            "skip_days": int(m.get("skip_days") if m.get("skip_days") is not None else 21),
            "trend_dma": int(m.get("trend_dma") or 200),
            "universe_top_n": int(m.get("universe_top_n") or bt.get("top_n", 500)),
            "keep_while_rank": int(m["keep_while_rank"]) if m.get("keep_while_rank") else None,
            "capital": cap, "slot_pct": slot_pct, "slot_value": cap * slot_pct / 100.0,
            "drawdown_warn_pct": float(m.get("drawdown_warn_pct") or 30.0),
            "history_start": m.get("history_start"),
            "min_price": float(bt["min_price"]), "min_avg_turnover_cr": float(bt["min_avg_turnover_cr"]),
            "min_atr_pct": float(bt.get("min_atr_pct") or 0.0), "slippage": float(bt["slippage_bps"]) / 1e4,
            "atr_period": int(settings["scanner"]["atr_period"]),
            "turnover_days": int(settings["scanner"]["volume_avg_days"])}


@dataclass
class Panel:
    """Wide frames (dates × symbols) of split-adjusted prices plus what the rule needs."""
    O: pd.DataFrame
    H: pd.DataFrame
    L: pd.DataFrame
    C: pd.DataFrame
    M: pd.DataFrame            # 12-1 momentum
    E: pd.DataFrame            # eligible (bool)
    D: pd.DataFrame            # trend DMA
    names: dict = field(default_factory=dict)     # symbol -> {"company", "sector"}

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.C.index


def build_panel(px: pd.DataFrame, top: pd.DataFrame | None, pr: dict, names: dict | None = None) -> Panel:
    """px: long frame (symbol, date, open, high, low, close[, turnover]) of adjusted prices, full history.
    top: (date, symbol) rows for the stocks in the top-N by turnover that day; None = no turnover filter."""
    px = px.copy()
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values(["symbol", "date"])
    parts = []
    for sym, g in px.groupby("symbol", sort=False):
        g = g.reset_index(drop=True)
        c = g["close"].astype(float)
        out = pd.DataFrame({"symbol": sym, "date": g["date"], "open": g["open"].astype(float),
                            "high": g["high"].astype(float), "low": g["low"].astype(float), "close": c})
        n = pr["trend_dma"]
        out["dma"] = c.rolling(n, min_periods=n).mean()
        a = atr_fn(out["high"], out["low"], c, pr["atr_period"])
        out["atr_pct"] = a / c * 100
        out["atr_ok"] = a.notna()
        nt = pr["turnover_days"]
        t = g["turnover"].astype(float) if "turnover" in g else c * g.get("volume", np.nan)
        out["turn_cr"] = t.rolling(nt, min_periods=nt).mean() / 1e7
        parts.append(out)
    if not parts:
        e = pd.DataFrame()
        return Panel(e, e, e, e, e, e, e, names or {})
    long = pd.concat(parts, ignore_index=True)
    wide = {k: long.pivot(index="date", columns="symbol", values=k).sort_index()
            for k in ("open", "high", "low", "close", "dma", "atr_pct", "turn_cr", "atr_ok")}
    C = wide["close"]
    M = C.shift(pr["skip_days"]) / C.shift(pr["lookback_days"]) - 1
    E = (wide["atr_ok"].fillna(False).astype(bool) & wide["dma"].notna() & (C >= pr["min_price"])
         & (C > wide["dma"]) & (wide["turn_cr"] >= pr["min_avg_turnover_cr"]) & M.notna())
    if pr["min_atr_pct"]:
        E &= wide["atr_pct"] >= pr["min_atr_pct"]
    if top is not None:
        t = top.copy()
        t["date"] = pd.to_datetime(t["date"])
        t["v"] = True
        T = t.pivot_table(index="date", columns="symbol", values="v", aggfunc="any")
        E &= T.reindex(index=C.index, columns=C.columns).fillna(False).astype(bool)
    return Panel(wide["open"], wide["high"], wide["low"], C, M, E.fillna(False).astype(bool), wide["dma"],
                 names or {})


def month_ends(dates: pd.DatetimeIndex, today: pd.Timestamp | None = None) -> list[pd.Timestamp]:
    """Last stored trading day of each month. The latest month counts only if its last stored day is
    the last weekday of that month (otherwise the month isn't over yet)."""
    if len(dates) == 0:
        return []
    s = pd.Series(dates, index=dates)
    ends = list(s.groupby(dates.to_period("M")).max())
    last = ends[-1]
    if (last + pd.offsets.BDay(1)).month == last.month:
        ends = ends[:-1]
    return [pd.Timestamp(x) for x in ends]


def ranking(panel: Panel, day) -> pd.DataFrame:
    """Every eligible stock on `day`, strongest first."""
    day = pd.Timestamp(day)
    if panel.C.empty or day not in panel.dates:
        return pd.DataFrame(columns=["rank", "symbol", "company", "sector", "mom_pct", "close", "above_dma_pct",
                                     "from_high_pct"])
    ok = panel.E.loc[day]
    m = panel.M.loc[day][ok].sort_values(ascending=False)
    c = panel.C.loc[day, m.index]
    hi = panel.H.loc[:day, m.index].tail(252).max()
    out = pd.DataFrame({"symbol": m.index, "mom_pct": m.to_numpy() * 100, "close": c.to_numpy(),
                        "above_dma_pct": (c / panel.D.loc[day, m.index] - 1).to_numpy() * 100,
                        "from_high_pct": (c / hi - 1).to_numpy() * 100})
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out.insert(2, "company", [panel.names.get(s, {}).get("company") for s in out["symbol"]])
    # stocks outside today's Nifty 500 list have no sector in the universe table
    out.insert(3, "sector", [panel.names.get(s, {}).get("sector") or "—" for s in out["symbol"]])
    return out


def pick(ranked: pd.DataFrame, holdings: list[str], pr: dict) -> list[str]:
    """The stocks to hold after this rebalance."""
    order = list(ranked["symbol"])
    n = pr["top_n"]
    if pr.get("keep_while_rank"):
        keep = set(order[:pr["keep_while_rank"]])
        kept = [s for s in holdings if s in keep]
        return kept + [s for s in order if s not in kept][:max(n - len(kept), 0)]
    return order[:n]


def changes(target: list[str], holdings: list[str]) -> dict:
    h = set(holdings)
    return {"buy": [s for s in target if s not in h], "sell": [s for s in holdings if s not in set(target)],
            "keep": [s for s in target if s in h]}


def simulate(panel: Panel, bench: pd.Series | None, pr: dict, costs: dict, start, end=None, ranker=None) -> dict:
    """Follow the rule from the close of `start` (a month-end; the first buys are at the next open)
    to `end` (default: the latest stored day). Returns equity, trades, holdings and the rebalance log.
    ranker(panel, day) gives the ranked stocks (default: `ranking`, 12-1 momentum); None from it means
    there is no list for that day, so the holdings stay as they are."""
    C, O = panel.C, panel.O
    start = pd.Timestamp(start)
    days = C.index[(C.index >= start) & ((C.index <= pd.Timestamp(end)) if end is not None else True)]
    cap, slot, slip = pr["capital"], pr["slot_value"], pr["slippage"]
    reb = set(d for d in month_ends(C.index) if d >= start)
    reb.add(start)
    lastvalid = C.apply(lambda x: x.last_valid_index())
    pos: dict[str, dict] = {}
    realized, trades, log, eq = 0.0, [], [], []
    pending: dict | None = None

    def sell(sym, px, day, why):
        nonlocal realized
        p = pos.pop(sym)
        xp = px * (1 - slip)
        gross, cost = trade_pnl("long", p["entry"], xp, p["qty"], costs)
        realized += gross - cost
        trades.append({"symbol": sym, "entry_date": p["date"], "entry": p["entry"], "qty": p["qty"],
                       "exit_date": day, "exit": xp, "pnl": gross - cost,
                       "ret_pct": (gross - cost) / (p["qty"] * p["entry"]) * 100, "why": why})

    for day in days:
        if pending is not None:                       # trade at today's open
            entry = {"signal_day": pending["day"], "trade_day": day, "buy": [], "sell": [], "keep": [],
                     "skipped": []}
            for sym in [s for s in pos if s not in pending["target"]]:
                px = O.at[day, sym] if np.isfinite(O.at[day, sym]) else C.at[day, sym]
                if np.isfinite(px):
                    sell(sym, px, day, "dropped out")
                    entry["sell"].append(sym)
            for sym in pending["target"]:
                if sym in pos:
                    entry["keep"].append(sym)
                    continue
                if len(pos) >= pr["top_n"] or not np.isfinite(O.at[day, sym]):
                    entry["skipped"].append(sym)
                    continue
                e = O.at[day, sym] * (1 + slip)
                qty = int(slot // e)
                if qty > 0:
                    pos[sym] = {"qty": qty, "entry": e, "date": day}
                    entry["buy"].append(sym)
                else:
                    entry["skipped"].append(sym)
            log.append(entry)
            pending = None
        for sym in list(pos):                         # data ends: sold at its last close
            if lastvalid[sym] is not None and day >= lastvalid[sym] and day < C.index[-1]:
                sell(sym, C[sym].loc[:day].dropna().iat[-1], day, "data ended")
        eq.append(cap + realized + _open_value(pos, C, day, costs, slip))
        if day in reb:
            ranked = (ranker or ranking)(panel, day)
            if ranked is None:
                continue
            pending = {"day": day, "target": pick(ranked, list(pos), pr)}
    last = days[-1] if len(days) else start
    hold = []
    for sym, p in pos.items():
        px = C[sym].loc[:last].dropna()
        now = float(px.iat[-1]) if len(px) else p["entry"]
        g, c = trade_pnl("long", p["entry"], now * (1 - slip), p["qty"], costs)
        hold.append({"symbol": sym, "entry_date": p["date"], "entry": p["entry"], "qty": p["qty"], "price": now,
                     "value": now * p["qty"], "pnl": g - c, "ret_pct": (g - c) / (p["qty"] * p["entry"]) * 100})
    equity = pd.Series(eq, index=days, dtype=float)
    out = {"start": start, "equity": equity, "trades": pd.DataFrame(trades), "holdings": pd.DataFrame(hold),
           "log": log, "pending": pending, "realized": realized,
           "next_holdings": list(pos)}
    out.update(stats(equity, bench, cap))
    return out


def _open_value(pos, C, day, costs, slip) -> float:
    v = 0.0
    for sym, p in pos.items():
        px = C.at[day, sym]
        if not np.isfinite(px):
            px = C[sym].loc[:day].dropna()
            if not len(px):
                continue
            px = px.iat[-1]
        g, c = trade_pnl("long", p["entry"], px * (1 - slip), p["qty"], costs)
        v += g - c
    return v


def _dd(vals: pd.Series) -> pd.Series:
    peak = vals.cummax()
    return (peak - vals) / peak * 100


def stats(equity: pd.Series, bench: pd.Series | None, cap: float) -> dict:
    """Return, drawdown and the Nifty 500 over the same days. Returns are simple (not annualised)
    plus a per-year rate when the period is at least a year."""
    if equity.empty:
        return {"ret_pct": 0.0, "dd_now_pct": 0.0, "max_dd_pct": 0.0, "bench": None}
    vals = pd.concat([pd.Series([cap], index=[equity.index[0] - pd.Timedelta(seconds=1)]), equity])
    dd = _dd(vals)
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    s = {"ret_pct": (equity.iat[-1] / cap - 1) * 100, "dd_now_pct": float(dd.iat[-1]),
         "max_dd_pct": float(dd.max()), "years": years,
         "ret_pct_yr": (equity.iat[-1] / cap - 1) * 100 / years if years >= 1 else None, "bench": None}
    if bench is not None and len(bench):
        b = bench.sort_index()
        b = b[b.index <= equity.index[-1]]
        b0 = b[b.index <= equity.index[0]]
        if len(b0):
            b = b[b.index >= b0.index[-1]]
            curve = cap * b / b.iat[0]
            s["bench"] = curve.reindex(equity.index, method="ffill")
            s["bench_ret_pct"] = (b.iat[-1] / b.iat[0] - 1) * 100
            s["bench_max_dd_pct"] = float(_dd(b).max())
            s["bench_ret_pct_yr"] = s["bench_ret_pct"] / years if years >= 1 else None
    return s


def yearly(equity: pd.Series, bench: pd.Series | None, cap: float) -> pd.DataFrame:
    """Calendar-year P/L as % of capital (slots don't compound), with the Nifty 500's % change."""
    if equity.empty:
        return pd.DataFrame()
    e = pd.concat([pd.Series([cap], index=[equity.index[0] - pd.Timedelta(days=1)]), equity])
    ends = e.groupby(e.index.year).last()
    prev = ends.shift(1).fillna(cap)
    out = pd.DataFrame({"year": ends.index, "pnl_pct_of_capital": ((ends - prev) / cap * 100).to_numpy()})
    if bench is not None and len(bench):
        b = bench.sort_index()
        b = b[(b.index >= equity.index[0] - pd.Timedelta(days=7)) & (b.index <= equity.index[-1])]
        be = b.groupby(b.index.year).last()
        bp = be.shift(1)
        bp.iloc[0] = b.iat[0]
        out["nifty500_pct"] = ((be / bp - 1) * 100).reindex(ends.index).to_numpy()
    dd = []
    for y in ends.index:
        v = equity[equity.index.year == y]
        dd.append(float(_dd(v).max()) if len(v) else np.nan)
    out["worst_fall_pct"] = dd
    return out


# ------------------------------------------------------------------ loading from the database
def top_by_turnover(store, settings, pr: dict, since=None) -> pd.DataFrame:
    """(date, symbol) of the top-N stocks by 20-day average turnover each day from `since` (no look-ahead;
    the same ranking as backtest.engine.top_turnover_days, limited to a date range)."""
    series = settings["universe"]["series"]
    series = [series] if isinstance(series, str) else list(series)
    ph = ",".join("?" * len(series))
    nt = pr["turnover_days"]
    since_sql, params = "", list(series)
    if since is not None:
        since_sql = "AND date >= ?"
        params.append((pd.Timestamp(since) - pd.Timedelta(days=nt * 2 + 20)).date())
    df = store.q(f"""
        WITH d AS (
            SELECT date, symbol, max(coalesce(turnover, close * volume)) AS t
            FROM prices WHERE series IN ({ph}) {since_sql}
              AND symbol NOT IN (SELECT DISTINCT symbol FROM prices WHERE isin LIKE 'INF%')
            GROUP BY date, symbol),
        a AS (
            SELECT date, symbol,
                   avg(t) OVER (PARTITION BY symbol ORDER BY date ROWS BETWEEN {nt - 1} PRECEDING AND CURRENT ROW)
                   AS avg_t
            FROM d),
        r AS (SELECT date, symbol, rank() OVER (PARTITION BY date ORDER BY avg_t DESC NULLS LAST) AS rk FROM a)
        SELECT date, symbol FROM r WHERE rk <= ?""", [*params, pr["universe_top_n"]])
    df["date"] = pd.to_datetime(df["date"])
    if since is not None:
        df = df[df["date"] >= pd.Timestamp(since)]
    return df


def load_panel(store, settings, since=None, batch: int = 200) -> Panel:
    """Panel for every stock that was in the turnover top-N on some day from `since` (None = all history).
    Prices are loaded in full so the split adjustment and the 12-month lookback are right."""
    pr = params(settings)
    top = top_by_turnover(store, settings, pr, since)
    funds = store.fund_symbols()
    syms = sorted(set(top["symbol"]) - funds)
    series = settings["universe"]["series"]
    series = [series] if isinstance(series, str) else list(series)
    parts = []
    for k in range(0, len(syms), batch):
        px = store.adjusted_prices(syms[k:k + batch], series=series)
        if not px.empty:
            parts.append(px)
    if not parts:
        return build_panel(pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close"]), None, pr)
    px = pd.concat(parts, ignore_index=True)
    if since is not None:            # keep enough history before `since` for the lookback and the DMA
        warm = pd.Timestamp(since) - pd.Timedelta(days=int(max(pr["lookback_days"], pr["trend_dma"]) * 1.6) + 30)
        px = px[pd.to_datetime(px["date"]) >= warm]
    uni = store.universe()
    names = {r.symbol: {"company": r.company, "sector": r.industry} for r in uni.itertuples()} if len(uni) else {}
    return build_panel(px, top, pr, names)


def load_bench(store, settings) -> pd.Series | None:
    b = store.index_prices(settings["benchmark"]["index_name"])
    return b.set_index("date")["close"].sort_index() if not b.empty else None


def next_month_end(day) -> pd.Timestamp:
    """The last weekday of the month after `day`'s month-end (or of `day`'s month if it isn't over).
    A guide only: an exchange holiday moves it a day earlier."""
    d = pd.Timestamp(day)
    me = d + pd.offsets.BMonthEnd(0)
    return me if me > d else d + pd.offsets.BMonthEnd(1)


def current(panel: Panel, pr: dict, holdings: list[str] | None = None) -> dict:
    """The list to hold from the latest completed month-end, and what changes versus `holdings`
    (your paper holdings before that rebalance; None = last month's list)."""
    ends = month_ends(panel.dates)
    if not ends:
        return {"as_of": None}
    me = ends[-1]
    ranked = ranking(panel, me)
    if holdings is None:
        holdings = pick(ranking(panel, ends[-2]), [], pr) if len(ends) > 1 else []
        vs = "last month's list"
    else:
        vs = "your paper holdings"
    target = pick(ranked, holdings, pr)
    ch = changes(target, holdings)
    tab = ranked[ranked["symbol"].isin(target)].copy()
    tab["action"] = ["KEEP" if s in ch["keep"] else "BUY" for s in tab["symbol"]]
    tab["qty"] = (pr["slot_value"] // tab["close"]).astype(int)
    tab["value"] = tab["qty"] * tab["close"]
    rk = dict(zip(ranked["symbol"], ranked["rank"]))
    sells = pd.DataFrame({"symbol": ch["sell"],
                          "company": [panel.names.get(s, {}).get("company") for s in ch["sell"]],
                          "rank": [rk.get(s) for s in ch["sell"]]})
    sells["why"] = [f"now ranked {int(rk[s])}" if s in rk else
                    "no longer qualifies (below its 200 DMA, too illiquid, or out of the turnover top list)"
                    for s in ch["sell"]]
    latest = panel.dates[-1]
    prov = None
    if latest > me:
        pr_rank = ranking(panel, latest)
        pt = pick(pr_rank, target, pr)
        prov = {"as_of": latest, "ranked": pr_rank, "target": pt, **changes(pt, target)}
    return {"as_of": me, "latest": latest, "ranked": ranked, "table": tab, "sells": sells, "vs": vs,
            "holdings_before": holdings, "target": target, **ch, "provisional": prov,
            "next_rebalance": next_month_end(latest if latest > me else me),
            "trade_day": (me + pd.offsets.BDay(1)) if latest == me else None}
