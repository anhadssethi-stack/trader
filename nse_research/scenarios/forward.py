"""Forward view: bull / base / bear SCENARIOS for a stock, a trade and a sector.

These are scenarios built from the stock's own history and its reported numbers, not
predictions. Two independent views are shown side by side, each with its arithmetic:

1. Trend view (price history). Take every past day on which the stock was in the same
   trend state as today, and look at what its price did over the next `horizon_days`:
       bear = 25th percentile of those returns, base = median, bull = 75th percentile.
   So "half the time, the next 3 months fell between bear and bull". Trend state:
       uptrend   = close above its 200 DMA and 50 DMA above 200 DMA
       downtrend = close below its 200 DMA and 50 DMA below 200 DMA
       mixed     = anything else
   Overlapping windows mean the samples are not independent, so the number of
   non-overlapping periods (samples ÷ horizon) is shown as well. If there are fewer than
   `min_samples` matching days, all days are used and the view says so.

2. Earnings and valuation view (12 months). Price in a year = price × (1 + EPS growth) ×
   (P/E then ÷ P/E now):
       base: EPS grows at its 3-year profit CAGR (5-year if 3 is missing); P/E unchanged
       bull: growth + `growth_spread_pp`; P/E moves to the sector median if that is higher
       bear: growth − `growth_spread_pp`; P/E moves to the sector median if that is lower
   Without a sector median, the P/E moves ± `pe_change_pct`. Growth is clipped to
   [growth_floor_pct, growth_cap_pct] so one odd year doesn't produce silly numbers.
   Loss-making companies (no positive P/E) get no valuation view.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

LABEL = "Scenario, not a prediction"


@dataclass
class Case:
    name: str                  # bull | base | bear
    ret_pct: float
    price: float | None = None
    note: str = ""


@dataclass
class ScenarioView:
    kind: str                  # trend | valuation
    title: str
    horizon: str
    cases: list[Case] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)   # how it was worked out
    available: bool = True

    def case(self, name: str) -> Case | None:
        return next((c for c in self.cases if c.name == name), None)

    def to_dict(self) -> dict:
        return asdict(self)


def _ok(x) -> bool:
    try:
        return x is not None and not math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def trend_state(close: pd.Series) -> pd.Series:
    """uptrend / downtrend / mixed for every day (NaN before 200 days of history)."""
    d50, d200 = close.rolling(50).mean(), close.rolling(200).mean()
    up = (close > d200) & (d50 > d200)
    down = (close < d200) & (d50 < d200)
    st = pd.Series(np.where(up, "uptrend", np.where(down, "downtrend", "mixed")), index=close.index)
    return st.where(d200.notna())


def trend_scenarios(close: pd.Series, cfg: dict, label: str = "stock") -> ScenarioView:
    """close: date-indexed closing prices (split-adjusted), oldest first."""
    h, need = int(cfg["horizon_days"]), int(cfg["min_samples"])
    view = ScenarioView("trend", f"Trend view ({label} price history)", f"next {h} trading days")
    close = close.dropna()
    if len(close) < 200 + h + 20:
        view.available = False
        view.lines.append(f"Needs at least {200 + h + 20} days of history; this {label} has {len(close)}.")
        return view
    state = trend_state(close)
    fwd = (close.shift(-h) / close - 1) * 100
    now = state.iloc[-1]
    a_now = ("an " if now[0] in "aeiou" else "a ") + now
    hist = pd.DataFrame({"state": state, "fwd": fwd}).dropna()
    same = hist[hist["state"] == now]
    used, cond = same, f"past days when it was also in {a_now}"
    if len(same) < need:
        used, cond = hist, (f"past days of every trend state (only {len(same)} were in {a_now}, "
                            f"fewer than {need}, so all days are used)")
    q = used["fwd"].quantile([0.25, 0.5, 0.75])
    p = float(close.iloc[-1])
    for name, v in (("bull", q[0.75]), ("base", q[0.5]), ("bear", q[0.25])):
        view.cases.append(Case(name, float(v), p * (1 + v / 100)))
    up_share = float((used["fwd"] > 0).mean() * 100)
    view.lines += [
        f"Today the {label} is in {a_now} (close vs 200 DMA, 50 DMA vs 200 DMA).",
        f"Over {len(used):,} {cond}, the next {h} days' return had median {q[0.5]:+.1f}%, "
        f"25th percentile {q[0.25]:+.1f}% and 75th percentile {q[0.75]:+.1f}%; it was positive "
        f"{up_share:.0f}% of the time.",
        f"Bear = 25th, base = median, bull = 75th percentile, so half of those periods ended between bear and bull. "
        f"The windows overlap: that is about {len(used) // h} separate {h}-day periods.",
    ]
    return view


def valuation_scenarios(fund: dict | None, price: float | None, cfg: dict) -> ScenarioView:
    """fund: one row of fundamentals/screen.build_screen (pe, profit_cagr_3y, sector_pe_median ...)."""
    view = ScenarioView("valuation", "Earnings and valuation view", "next 12 months")
    if not fund:
        view.available = False
        view.lines.append("No fundamentals stored for this stock yet.")
        return view
    pe, med = fund.get("pe"), fund.get("sector_pe_median")
    price = price if _ok(price) else fund.get("price")
    if not _ok(pe) or pe <= 0 or not _ok(price):
        view.available = False
        view.lines.append("No positive P/E (loss-making, or no earnings data), so no valuation view.")
        return view
    g, src = fund.get("profit_cagr_3y"), "3-year profit CAGR"
    if not _ok(g):
        g, src = fund.get("profit_cagr_5y"), "5-year profit CAGR"
    if not _ok(g):
        view.available = False
        view.lines.append("No 3- or 5-year profit history, so no earnings growth to project.")
        return view
    lo, hi, sp = cfg["growth_floor_pct"], cfg["growth_cap_pct"], cfg["growth_spread_pp"]
    g_raw = float(g)
    g = min(max(g_raw, lo), hi)
    have_med = _ok(med) and med > 0
    pe_bull = max(pe, med) if have_med else pe * (1 + cfg["pe_change_pct"] / 100)
    pe_bear = min(pe, med) if have_med else pe * (1 - cfg["pe_change_pct"] / 100)
    cases = {"bull": (min(g + sp, hi), pe_bull), "base": (g, pe), "bear": (max(g - sp, lo), pe_bear)}
    for name, (gg, pe_t) in cases.items():
        r = ((1 + gg / 100) * (pe_t / pe) - 1) * 100
        view.cases.append(Case(name, r, price * (1 + r / 100),
                               f"EPS {gg:+.0f}%, P/E {pe:.1f} → {pe_t:.1f}"))
    clip = f" (clipped from {g_raw:+.1f}%)" if g != g_raw else ""
    view.lines += [
        f"Base: earnings grow at the {src}, {g:+.1f}%{clip}, and the P/E stays at {pe:.1f}.",
        f"Bull: growth {sp:g} points higher; bear: {sp:g} points lower.",
        (f"P/E: bull moves to the higher of today's {pe:.1f} and the {fund.get('peer_group') or 'sector'} median "
         f"{med:.1f}; bear to the lower." if have_med else
         f"No sector median P/E, so the P/E moves ±{cfg['pe_change_pct']:g}% in bull and bear."),
        "Price = today's price × (1 + EPS growth) × (P/E then ÷ P/E now). Dividends are left out.",
    ]
    return view


def vs_plan(view: ScenarioView, plan) -> list[str]:
    """Where a trade plan's stop and targets sit against a scenario view."""
    if not view.available or plan is None or plan.side is None or plan.stop is None:
        return []
    out, entry = [], plan.entry
    sgn = 1 if plan.side == "long" else -1
    lv = {"the stop": plan.stop, "target 1": plan.t1.price if plan.t1 else None,
          "target 2": plan.t2.price if plan.t2 else None}
    for c in view.cases:
        if c.price is None:
            continue
        move = (c.price - entry) * sgn
        reached = [k for k, v in lv.items() if v is not None and k != "the stop" and move >= (v - entry) * sgn]
        hit_stop = move <= (plan.stop - entry) * sgn
        if hit_stop:
            what = "beyond the stop"
        elif reached:
            what = "past " + " and ".join(reached)
        else:
            what = "between the stop and target 1"
        out.append(f"If the price follows the {c.name} case ({c.ret_pct:+.1f}%, ₹{c.price:,.2f}), it ends {what}.")
    return out


def stock_view(close: pd.Series, fund: dict | None, cfg: dict) -> list[ScenarioView]:
    price = float(close.dropna().iloc[-1]) if len(close.dropna()) else None
    raw = fund.get("price") if fund else None   # the valuation view uses the unadjusted price
    return [trend_scenarios(close, cfg, "stock"), valuation_scenarios(fund, raw or price, cfg)]


def views_table(views: list[ScenarioView]) -> pd.DataFrame:
    rows = []
    for v in views:
        if not v.available:
            continue
        for c in v.cases:
            rows.append({"view": v.title, "horizon": v.horizon, "case": c.name, "return_pct": c.ret_pct,
                         "price": c.price, "how": c.note})
    return pd.DataFrame(rows)


def sector_history(settings, store, sector: str, years: int = 10) -> pd.Series:
    """Equal-weight index of the sector's CURRENT members over `years` (so it carries
    survivorship bias: stocks that left the sector or the index are not in it)."""
    from ..sectors.rotation import sector_index
    uni = store.universe().drop_duplicates("symbol").set_index("symbol")["industry"]
    syms = uni[uni == sector].index.tolist()
    last = store.last_price_date()
    if not syms or last is None:
        return pd.Series(dtype=float)
    start = (pd.Timestamp(last) - pd.DateOffset(years=years)).date()
    px = store.adjusted_prices(syms, start=start, series=settings["universe"]["series"])
    if px.empty:
        return pd.Series(dtype=float)
    closes = px.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
    closes.index = pd.to_datetime(closes.index)
    idx = sector_index(closes.sort_index(), pd.Series(sector, index=closes.columns),
                       settings["sectors"]["max_daily_move_pct"])
    return idx[sector] if sector in idx else pd.Series(dtype=float)
