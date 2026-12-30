"""Monthly scorecard: your real trades, the app's plans followed forward, and the momentum paper portfolio,
month by month, each against the Nifty 500.

What each column counts (fixed rules, so the numbers can't be tuned after the fact):
- My trades (data/trades.yaml): trades CLOSED in the month, P/L after brokerage and taxes. Open trades are
  not in the months; the totals show them separately at the latest close.
- App plans (Track record page): plans that FINISHED in the month (stop, target 1 or time limit), with the
  plan's quantity, after costs. Plans still running are left out, as on the Track record page.
- Momentum paper (Momentum page): the change in the paper portfolio's value over the month, marked to the
  month's last close net of selling costs. It counts open positions, so it moves every month.
- Nifty 500: last close of the month vs last close of the month before.
- "% of capital" = the month's ₹ P/L ÷ profile.capital (momentum: ÷ its own capital). That is the fair
  account-level comparison with the index's % change. "vs Nifty, same days" for trades and plans compares
  each trade's own % move with the Nifty 500 over that trade's own days.
- Low confidence: fewer than backtest.min_trades_reliable closed trades/plans, or fewer than
  scorecard.min_months_reliable months of momentum paper trading. Below that, results can easily be luck.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DISCLAIMER = ("Decision-support tool only. Not investment advice. The author is not a SEBI-registered "
              "investment adviser or research analyst. Past results, real or paper, do not predict future ones.")

SOURCES = {"mine": "My trades", "plans": "App plans", "momentum": "Momentum paper"}


def params(settings) -> dict:
    sc = dict(settings.get("scorecard") or {})
    return {"months": int(sc.get("months") or 12),
            "min_months_reliable": int(sc.get("min_months_reliable") or 12),
            "min_trades_reliable": int(settings["backtest"].get("min_trades_reliable", 30)),
            "capital": float(settings["profile"]["capital"]),
            "write_monthly_report": bool(sc.get("write_monthly_report", True))}


# ------------------------------------------------------------------ benchmark helpers
def _bench(bench) -> pd.Series:
    if bench is None:
        return pd.Series(dtype=float)
    if isinstance(bench, pd.DataFrame):
        if bench.empty:
            return pd.Series(dtype=float)
        bench = bench.assign(date=pd.to_datetime(bench["date"])).set_index("date")["close"]
    b = bench.dropna().astype(float)
    b.index = pd.to_datetime(b.index)
    return b.sort_index()


def bench_months(bench) -> pd.Series:
    """Nifty 500 % change per calendar month (Period index): last close vs the previous month's last close.
    The first stored month has no previous close and is left out."""
    b = _bench(bench)
    if b.empty:
        return pd.Series(dtype=float)
    ends = b.groupby(b.index.to_period("M")).last()
    return ((ends / ends.shift(1) - 1) * 100).dropna()


def bench_between(bench, start, end) -> float | None:
    """Nifty 500 % change from the close before `start` to the close on/before `end`."""
    b = _bench(bench)
    b0, b1 = b[b.index < pd.Timestamp(start)], b[b.index <= pd.Timestamp(end)]
    if not len(b0) or not len(b1):
        return None
    return float((b1.iat[-1] / b0.iat[-1] - 1) * 100)


# ------------------------------------------------------------------ normalising the three sources
def closed_from_trades(tab: pd.DataFrame, bench) -> pd.DataFrame:
    """Closed real trades (portfolio.trades.table rows) → exit_date, pnl, r, move_pct, nifty_pct."""
    cols = ["exit_date", "entry_date", "symbol", "pnl", "r", "move_pct", "nifty_pct"]
    if tab is None or tab.empty:
        return pd.DataFrame(columns=cols)
    c = tab[tab["status"] == "closed"].copy()
    if c.empty:
        return pd.DataFrame(columns=cols)
    c["exit_date"] = pd.to_datetime(c["exit_date"])
    c["entry_date"] = pd.to_datetime(c["entry_date"])
    # A trade you entered during the day: the index from the close before entry, like the track record.
    c["nifty_pct"] = [bench_between(bench, e, x) for e, x in zip(c["entry_date"], c["exit_date"])]
    return c[cols].reset_index(drop=True)


def closed_from_track(tr: pd.DataFrame) -> pd.DataFrame:
    cols = ["exit_date", "entry_date", "symbol", "pnl", "r", "move_pct", "nifty_pct"]
    if tr is None or tr.empty:
        return pd.DataFrame(columns=cols)
    c = tr[tr["status"] == "closed"].copy()
    if c.empty:
        return pd.DataFrame(columns=cols)
    c["exit_date"] = pd.to_datetime(c["exit_date"])
    c["entry_date"] = pd.to_datetime(c["entry_date"])
    return c[cols].reset_index(drop=True)


def _per_month(closed: pd.DataFrame, capital: float) -> pd.DataFrame:
    if closed.empty:
        return pd.DataFrame(columns=["n", "wins", "pnl", "pct_capital", "avg_r", "avg_move_pct", "vs_nifty_pp"])
    c = closed.copy()
    for k in ("pnl", "r", "move_pct", "nifty_pct"):
        c[k] = pd.to_numeric(c[k], errors="coerce")
    c["vs"] = c["move_pct"] - c["nifty_pct"]
    g = c.groupby(c["exit_date"].dt.to_period("M"))
    out = pd.DataFrame({"n": g.size(), "wins": g["pnl"].apply(lambda x: int((x > 0).sum())),
                        "pnl": g["pnl"].sum(min_count=1), "avg_r": g["r"].mean(),
                        "avg_move_pct": g["move_pct"].mean(), "vs_nifty_pp": g["vs"].mean()})
    out["pct_capital"] = out["pnl"] / capital * 100
    return out


def momentum_months(equity: pd.Series | None, capital: float) -> pd.DataFrame:
    """Paper portfolio P/L per month from its daily value, starting from `capital`. The portfolio is formed at
    a month-end close and bought at the next open, so that one formation day is not a month of its own."""
    if equity is None or len(equity) == 0:
        return pd.DataFrame(columns=["pnl", "pct_capital", "value"])
    e = equity.sort_index()
    per = e.index.to_period("M")
    if (per == per[0]).sum() == 1 and len(e) > 1:
        e, per = e.iloc[1:], per[1:]
    ends = e.groupby(per).last()
    prev = ends.shift(1).fillna(capital)
    return pd.DataFrame({"pnl": ends - prev, "pct_capital": (ends - prev) / capital * 100, "value": ends})


# ------------------------------------------------------------------ the scorecard
def build(settings, trades_tab: pd.DataFrame | None, track_df: pd.DataFrame | None,
          mom: dict | None, bench, today=None) -> dict:
    """trades_tab: portfolio.trades.table(...); track_df: plans.track.load(...); mom: momentum.strategy.simulate
    result for the paper portfolio (None if not started); bench: Nifty 500 (date, close) or a Series.
    Returns {"months": wide DataFrame, newest first, "totals": per source, "as_of": latest price day}."""
    p = params(settings)
    cap = p["capital"]
    b = _bench(bench)
    mine = closed_from_trades(trades_tab, b)
    plans = closed_from_track(track_df)
    m_eq = mom["equity"] if mom else None
    from .momentum.strategy import params as mom_params
    m_cap = float((mom or {}).get("capital") or mom_params(settings)["capital"])
    parts = {"mine": _per_month(mine, cap), "plans": _per_month(plans, cap),
             "momentum": momentum_months(m_eq, m_cap)}
    bm = bench_months(b)
    # Months shown: from the first month any source has a result to the latest month anything has data for.
    as_of = b.index.max() if len(b) else None
    firsts = [df.index.min() for df in parts.values() if len(df)]
    lasts = [df.index.max() for df in parts.values() if len(df)]
    lasts += [pd.Timestamp(d).to_period("M") for d in (as_of, today) if d is not None]
    if not firsts:
        months = pd.DataFrame()
    else:
        idx = pd.period_range(min(firsts), max(lasts), freq="M")
        months = pd.DataFrame(index=idx)
        months["nifty_pct"] = bm.reindex(idx)
        for k, df in parts.items():
            for col in df.columns:
                if col == "value":
                    continue
                months[f"{k}_{col}"] = df[col].reindex(idx)
        for k in ("mine", "plans"):
            months[f"{k}_n"] = months[f"{k}_n"].fillna(0).astype(int)
            months[f"{k}_wins"] = months[f"{k}_wins"].fillna(0).astype(int)
        for k in ("mine", "plans", "momentum"):
            months[f"{k}_vs_nifty_month_pp"] = months[f"{k}_pct_capital"] - months["nifty_pct"]
        if m_eq is not None and len(m_eq):
            started = parts["momentum"].index.min() if len(parts["momentum"]) else m_eq.index.min().to_period("M")
            months.loc[months.index < started, [c for c in months if c.startswith("momentum_")]] = np.nan
        months = months.iloc[::-1]
        months.index.name = "month"

    totals = {"mine": _totals(mine, cap, b, p["min_trades_reliable"]),
              "plans": _totals(plans, cap, b, p["min_trades_reliable"]),
              "momentum": _mom_totals(mom, m_cap, p["min_months_reliable"])}
    if trades_tab is not None and len(trades_tab):
        o = trades_tab[trades_tab["status"] == "open"]
        totals["mine"]["open"] = int(len(o))
        totals["mine"]["unrealised"] = float(pd.to_numeric(o["pnl"], errors="coerce").fillna(0).sum())
    if track_df is not None and len(track_df):
        totals["plans"]["open"] = int((track_df["status"] == "open").sum())
    return {"months": months, "totals": totals, "as_of": as_of, "capital": cap, "momentum_capital": m_cap,
            "min_trades_reliable": p["min_trades_reliable"], "min_months_reliable": p["min_months_reliable"]}


def _totals(closed: pd.DataFrame, cap: float, bench, min_reliable: int) -> dict:
    n = len(closed)
    t = {"closed": n, "low_confidence": n < min_reliable, "open": 0}
    if not n:
        return t
    pnl = pd.to_numeric(closed["pnl"], errors="coerce")
    mv = pd.to_numeric(closed["move_pct"], errors="coerce")
    nf = pd.to_numeric(closed["nifty_pct"], errors="coerce")
    start, end = closed["entry_date"].min(), closed["exit_date"].max()
    t.update(wins=int((pnl > 0).sum()), win_rate=float((pnl > 0).mean() * 100), pnl=float(pnl.sum()),
             pct_capital=float(pnl.sum() / cap * 100), avg_r=float(pd.to_numeric(closed["r"], errors="coerce").mean()),
             avg_move_pct=float(mv.mean()), avg_nifty_pct=float(nf.mean()) if nf.notna().any() else None,
             beat_nifty_pct=float(((mv - nf) > 0)[nf.notna()].mean() * 100) if nf.notna().any() else None,
             start=start, end=end, nifty_span_pct=bench_between(bench, start, end))
    return t


def _mom_totals(mom: dict | None, cap: float, min_months: int) -> dict:
    if not mom or mom.get("equity") is None or not len(mom["equity"]):
        return {"started": bool(mom), "months": 0, "low_confidence": True}
    e = mom["equity"]
    months = len(momentum_months(e, cap))
    t = {"started": True, "months": months, "low_confidence": months < min_months,
         "pnl": float(e.iat[-1] - cap), "pct_capital": float((e.iat[-1] / cap - 1) * 100),
         "max_dd_pct": mom.get("max_dd_pct"), "dd_now_pct": mom.get("dd_now_pct"),
         "nifty_span_pct": mom.get("bench_ret_pct"), "start": e.index.min(), "end": e.index.max()}
    tr = mom.get("trades")
    t["sold"] = int(len(tr)) if tr is not None else 0
    return t


# ------------------------------------------------------------------ text (CLI, daily run, monthly file)
def _m(x) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "n/a"
    return f"-₹{-x:,.0f}" if x < 0 else f"₹{x:,.0f}"


def _p(x, nd=1) -> str:
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:+.{nd}f}%"


def month_lines(sc: dict, month) -> list[str]:
    """Plain-English lines for one month (a Period or 'YYYY-MM')."""
    mo = pd.Period(month, freq="M")
    df = sc["months"]
    if df.empty or mo not in df.index:
        return [f"Nothing to score for {mo:%B %Y} yet."]
    r = df.loc[mo]
    L = [f"Nifty 500: {_p(r['nifty_pct'])}."]
    for k in ("mine", "plans"):
        n = int(r[f"{k}_n"])
        if not n:
            L.append(f"{SOURCES[k]}: none closed in the month.")
            continue
        s = (f"{SOURCES[k]}: {n} closed, {int(r[f'{k}_wins'])} made money, {_m(r[f'{k}_pnl'])} after costs "
             f"({_p(r[f'{k}_pct_capital'], 2)} of capital), average {r[f'{k}_avg_r']:+.2f}R")
        if r[f"{k}_vs_nifty_pp"] == r[f"{k}_vs_nifty_pp"]:
            s += f"; each trade's move vs the Nifty 500 over its own days: {r[f'{k}_vs_nifty_pp']:+.1f} pts on average"
        L.append(s + ".")
    if r.get("momentum_pnl") == r.get("momentum_pnl") and r.get("momentum_pnl") is not None:
        L.append(f"{SOURCES['momentum']}: {_m(r['momentum_pnl'])} ({_p(r['momentum_pct_capital'], 2)} of its "
                 f"{_m(sc['momentum_capital'])}), vs Nifty 500 {_p(r['nifty_pct'])}.")
    else:
        L.append(f"{SOURCES['momentum']}: not running in the month.")
    return L


def totals_lines(sc: dict) -> list[str]:
    T, mr, mm = sc["totals"], sc["min_trades_reliable"], sc["min_months_reliable"]
    L = []
    for k in ("mine", "plans"):
        t = T[k]
        if not t["closed"]:
            L.append(f"{SOURCES[k]}: none closed yet ({t.get('open', 0)} open).")
            continue
        s = (f"{SOURCES[k]}: {t['closed']} closed since {t['start']:%d %b %Y}, {t['win_rate']:.0f}% made money, "
             f"{_m(t['pnl'])} ({_p(t['pct_capital'], 2)} of capital), average {t['avg_r']:+.2f}R")
        if t.get("nifty_span_pct") is not None:
            s += f"; Nifty 500 over the same span {_p(t['nifty_span_pct'])}"
        if t.get("beat_nifty_pct") is not None:
            s += f"; beat the index over their own days {t['beat_nifty_pct']:.0f}% of the time"
        s += f". {t.get('open', 0)} still open"
        if k == "mine" and t.get("open"):
            s += f" ({_m(t.get('unrealised', 0))} unrealised)"
        s += "."
        if t["low_confidence"]:
            s += f" LOW CONFIDENCE: fewer than {mr} closed."
        L.append(s)
    t = T["momentum"]
    if not t.get("started"):
        L.append(f"{SOURCES['momentum']}: not started (Momentum page → Start paper trading).")
    elif not t["months"]:
        L.append(f"{SOURCES['momentum']}: started, waiting for the first month-end to form the portfolio.")
    else:
        s = (f"{SOURCES['momentum']}: {_m(t['pnl'])} ({_p(t['pct_capital'], 2)}) since {t['start']:%d %b %Y}, "
             f"Nifty 500 {_p(t.get('nifty_span_pct'))} over the same days; worst fall so far "
             f"{(t.get('max_dd_pct') or 0):.1f}%.")
        if t["low_confidence"]:
            s += f" LOW CONFIDENCE: {t['months']} month(s) of {mm} needed."
        L.append(s)
    return L


def markdown(sc: dict, month=None) -> str:
    """Report for one month (default: the latest month in the table) plus the totals and a month table."""
    df = sc["months"]
    if month is None and not df.empty:
        month = df.index[0]
    title = f"{pd.Period(month, freq='M'):%B %Y}" if month is not None else "no data yet"
    L = [f"# Monthly scorecard: {title}", "", f"> {DISCLAIMER}", ""]
    if month is not None:
        L += ["## The month", ""] + [f"- {x}" for x in month_lines(sc, month)] + [""]
    L += ["## Since the start", ""] + [f"- {x}" for x in totals_lines(sc)] + [""]
    if not df.empty:
        L += ["## Month by month (% of capital; Nifty 500 % change)", "",
              "| Month | Nifty 500 | My trades | App plans | Momentum paper |", "|---|---|---|---|---|"]
        for mo, r in df.head(params_months(sc)).iterrows():
            cells = []
            for k in ("mine", "plans"):
                cells.append(f"{_p(r[f'{k}_pct_capital'], 2)} ({int(r[f'{k}_n'])})" if r[f"{k}_n"] else "–")
            mp = r.get("momentum_pct_capital")
            cells.append(_p(mp, 2) if mp == mp and mp is not None else "–")
            L.append(f"| {mo:%b %Y} | {_p(r['nifty_pct'])} | " + " | ".join(cells) + " |")
        L += ["", "Trades and plans count only what closed in the month (number closed in brackets); momentum is the "
              "change in the paper portfolio's value. % of capital = ₹ P/L ÷ capital, the fair comparison with the "
              "index's % change.", ""]
    L += [f"_{DISCLAIMER}_", ""]
    return "\n".join(L)


def params_months(sc: dict) -> int:
    return int(sc.get("months_shown") or 12)


# ------------------------------------------------------------------ loading everything from the store
def load_momentum_paper(store, settings) -> dict | None:
    """The momentum paper portfolio's simulation from its start, or None if paper trading isn't on."""
    from .momentum import paper, strategy as ms
    state = paper.load(settings)
    if not state:
        return None
    since = pd.Timestamp(state["start_after"]) - pd.Timedelta(days=40)
    panel = ms.load_panel(store, settings, str(since.date()))
    if panel.C.empty:
        return {"equity": pd.Series(dtype=float)}
    first = paper.first_rebalance(panel, state["start_after"])
    if first is None:
        return {"equity": pd.Series(dtype=float)}
    pr = ms.params(settings)
    res = ms.simulate(panel, ms.load_bench(store, settings), pr, settings["costs"], first)
    res["capital"] = pr["capital"]
    return res


def latest_closes(store, settings) -> dict:
    last = store.last_price_date()
    if last is None:
        return {}
    ser = settings["universe"]["series"]
    ser = [ser] if isinstance(ser, str) else list(ser)
    df = store.q(f"SELECT symbol, max(close) AS close FROM prices WHERE date = ? AND series IN "
                 f"({','.join('?' * len(ser))}) GROUP BY symbol", [last, *ser])
    return dict(zip(df["symbol"], df["close"].astype(float)))


def load(store, settings, with_momentum: bool = True) -> dict:
    from .plans import track
    from .portfolio import trades as tj
    book = tj.adjusted(tj.load(settings), store, settings["universe"]["series"])
    tab = tj.table(book, latest_closes(store, settings), settings["costs"])
    tr = track.load(store, settings)
    mom = load_momentum_paper(store, settings) if with_momentum else None
    bench = store.index_prices(settings["benchmark"]["index_name"])
    sc = build(settings, tab, tr, mom, bench)
    sc["months_shown"] = params(settings)["months"]
    return sc


def write_month_report(settings, store, out_dir: Path, today=None) -> Path | None:
    """Write scorecard-YYYY-MM.md for the latest COMPLETED month (the month before the latest price day's),
    once. Returns the path if a new file was written."""
    last = store.last_price_date()
    if last is None:
        return None
    month = pd.Timestamp(last).to_period("M") - 1
    path = Path(out_dir) / f"scorecard-{month:%Y-%m}.md"
    if path.exists():
        return None
    sc = load(store, settings)
    if sc["months"].empty or month not in sc["months"].index:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown(sc, month), encoding="utf-8")
    return path
