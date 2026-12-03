"""Trade plans for scanner candidates: BUY / SELL / AVOID, entry zone, stop, two
targets, risk:reward, position size and rupee P/L at each level.

A *candidate* is a stock where at least one backtested setup (backtest/setups.py)
fired on the latest day. The setup decides the direction (long setups → BUY,
short setups → SELL). The plan then checks a fixed list of reasons to AVOID it.
Each check that fires is listed in the plan with its numbers, and so is each
warning that doesn't change the signal. Nothing is blended into a score.

How the numbers are set (settings.yaml → trade_plan):
- Entry: the next session's open, if it opens inside the zone last close ± entry_zone_atr × ATR.
  The levels below are worked out from the last close; recompute them from your fill.
- Stop (ATR): entry ∓ stop_atr × ATR(14). stop_atr defaults to the backtest's, so the
  historical hit rates refer to the same stop.
- Stop (structure): just beyond the nearest support (resistance for a short), used
  only when stop_method = structure and it is between structure_min_atr and
  structure_max_atr ATRs away. Otherwise the ATR stop is used and the plan says why.
- Target 1: the nearest resistance (support for a short) if it is between min_rr and
  t2_r risk-multiples away, else entry ± t1_r × risk. Target 2: entry ± t2_r × risk.
- AVOID when the nearest resistance (support for a short) is closer than min_room_r
  (min_room_r_short for shorts) risk-multiples: research round 2 found longs with
  resistance under 1.5R away lost money out of sample (research/README.md).
- Quantity: risk amount (capital × risk %) ÷ risk per share, capped so the position is
  at most max_position_pct of capital. Rupee P/L at stop and targets is after costs
  (backtest/costs.py) but before slippage.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import pandas as pd

from ..backtest.costs import trade_costs
from ..backtest.setups import SETUP_BY_ID


@dataclass
class Level:
    price: float
    r: float                   # distance from entry in risk multiples
    pnl: float                 # rupees after costs for the planned quantity
    note: str = ""


@dataclass
class TradePlan:
    symbol: str
    signal: str                # BUY | SELL | AVOID
    side: str | None           # long | short | None
    setups: list[str]
    entry: float
    entry_low: float
    entry_high: float
    atr: float
    stop: float | None = None
    stop_method: str = ""
    stop_note: str = ""
    alt_stop: float | None = None
    alt_stop_note: str = ""
    t1: Level | None = None
    t2: Level | None = None
    stop_level: Level | None = None
    qty: int = 0
    qty_capped: bool = False
    position_value: float = 0.0
    risk_rupees: float = 0.0
    risk_pct_capital: float = 0.0
    segment: str = ""
    ref_setup: str | None = None
    history: list[str] = field(default_factory=list)   # "hit target before stop X% over N trades"
    avoid: list[str] = field(default_factory=list)     # reasons the signal is AVOID
    warnings: list[str] = field(default_factory=list)  # things to check; the signal stands
    reasons: list[str] = field(default_factory=list)   # why the stock is a candidate at all
    sector: str | None = None
    quadrant: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def rr1(self) -> float | None:
        return self.t1.r if self.t1 else None

    @property
    def rr2(self) -> float | None:
        return self.t2.r if self.t2 else None


def _ok(x) -> bool:
    try:
        return x is not None and not math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def _rs(x: float) -> str:
    return f"₹{x:,.2f}"


def size_position(entry: float, stop: float, risk_amount: float, max_value: float) -> tuple[int, bool]:
    """Quantity = risk amount ÷ risk per share, capped at max_value of stock. Returns (qty, capped)."""
    per_share = abs(entry - stop)
    if per_share <= 0 or entry <= 0:
        return 0, False
    by_risk = math.floor(risk_amount / per_share)
    by_cap = math.floor(max_value / entry)
    return (by_cap, True) if by_cap < by_risk else (by_risk, False)


def pnl_after_costs(entry: float, exit_: float, qty: int, side: str, costs_cfg: dict) -> float:
    if qty <= 0:
        return 0.0
    seg = "delivery" if side == "long" else "futures"
    if side == "long":
        buy, sell = entry * qty, exit_ * qty
        gross = sell - buy
    else:
        sell, buy = entry * qty, exit_ * qty
        gross = sell - buy
    return gross - trade_costs(buy, sell, seg, costs_cfg).total


def _setup_stats(bt_table: pd.DataFrame | None, sid: str) -> dict | None:
    if bt_table is None or bt_table.empty or sid not in set(bt_table["setup"]):
        return None
    return bt_table[bt_table["setup"] == sid].iloc[0].to_dict()


def _hit_sentence(stats: dict, r_mult: float, r_levels: list, label: str, min_reliable: int) -> str | None:
    """'Historically hit target before stop' for the smallest measured R level at or beyond r_mult."""
    n = int(stats.get("trades") or 0)
    if n == 0:
        return None
    lv = next((x for x in sorted(r_levels) if x >= r_mult - 1e-9), None)
    if lv is None:
        return (f"{label} ({r_mult:.1f}R) is beyond the largest level the backtest measures "
                f"({max(r_levels)}R), so there is no historical rate for it.")
    pct, ci = stats.get(f"hit_{lv}r_pct"), stats.get(f"hit_{lv}r_ci")
    if not _ok(pct):
        return None
    rng = f" (95% range {ci[0]:.0f}–{ci[1]:.0f}%)" if isinstance(ci, (list, tuple)) and len(ci) == 2 else ""
    approx = "" if abs(lv - r_mult) < 1e-9 else f", measured at {lv}R since {r_mult:.1f}R isn't a tested level"
    s = (f"{label}: this setup historically reached {lv}R before its stop {pct:.0f}% of the time "
         f"over {n} trades{rng}{approx}.")
    if n < min_reliable:
        s += f" LOW CONFIDENCE: fewer than {min_reliable} trades."
    return s


def build_plan(row: dict | pd.Series, settings, bt_table: pd.DataFrame | None = None,
               fund: dict | None = None, sector: dict | None = None,
               setup_ids: list[str] | None = None) -> TradePlan:
    """row: one scanner result (see scanner/engine.py analyse_symbol).
    bt_table: backtest summary per setup (backtest/stats.setup_summary_table).
    fund: fundamentals screen row for the stock (n_red, red_flags), if any.
    sector: sector table row (sector, quadrant, rs_rank_now ...), if any.
    setup_ids: override which setups count (default: row['setups_today'])."""
    row = dict(row)
    tp, bt, prof = settings["trade_plan"], settings["backtest"], settings["profile"]
    close, atr = float(row["close"]), float(row.get("atr") or float("nan"))
    sym = row["symbol"]
    fired = [s for s in (setup_ids if setup_ids is not None else (row.get("setups_today") or []))
             if s in SETUP_BY_ID]
    longs = [s for s in fired if SETUP_BY_ID[s].side == "long"]
    shorts = [s for s in fired if SETUP_BY_ID[s].side == "short"]
    z = tp["entry_zone_atr"] * atr if _ok(atr) else 0.0
    plan = TradePlan(symbol=sym, signal="AVOID", side=None, setups=fired, entry=close,
                     entry_low=close - z, entry_high=close + z, atr=atr)
    if sector:
        plan.sector, plan.quadrant = sector.get("sector"), sector.get("quadrant")
    for s in fired:
        plan.reasons.append(f"{SETUP_BY_ID[s].name}: {SETUP_BY_ID[s].logic}")

    if not fired:
        plan.avoid.append("No backtested setup fired on the latest day, so there is no tested entry here.")
        return plan
    if longs and shorts:
        plan.avoid.append("Long and short setups fired on the same day ("
                          + ", ".join(SETUP_BY_ID[s].name for s in fired) + "): the signals conflict.")
        return plan
    side = "long" if longs else "short"
    plan.side = side
    plan.segment = "cash delivery" if side == "long" else "stock futures"
    sgn = 1.0 if side == "long" else -1.0
    if not _ok(atr) or atr <= 0:
        plan.avoid.append("ATR is missing, so no stop can be set.")
        return plan
    if side == "short" and not row.get("short_possible", False):
        plan.avoid.append("Short setup, but the stock is not in F&O: a multi-day short isn't possible "
                          "(cash-market shorts must be closed the same day). Treat it as a reason not to hold it.")

    # ---------------------------------------------------------------- stop
    k = tp.get("stop_atr") or bt["stop_atr"]
    atr_stop = close - sgn * k * atr
    sup, res = row.get("support"), row.get("resistance")
    struct_lvl = sup if side == "long" else res
    struct_stop, struct_note = None, ""
    if _ok(struct_lvl):
        struct_stop = float(struct_lvl) - sgn * tp["structure_buffer_atr"] * atr
        dist = abs(close - struct_stop) / atr
        what = "support" if side == "long" else "resistance"
        if (side == "long" and struct_stop >= close) or (side == "short" and struct_stop <= close):
            struct_stop, struct_note = None, f"The nearest {what} is on the wrong side of the price."
        elif dist < tp["structure_min_atr"]:
            struct_note = (f"Structure stop {_rs(struct_stop)} (beyond {what} {_rs(float(struct_lvl))}) is only "
                           f"{dist:.1f} ATR away, tighter than {tp['structure_min_atr']} ATR: likely to be hit by noise.")
        elif dist > tp["structure_max_atr"]:
            struct_note = (f"Structure stop {_rs(struct_stop)} (beyond {what} {_rs(float(struct_lvl))}) is "
                           f"{dist:.1f} ATR away, wider than {tp['structure_max_atr']} ATR.")
        else:
            struct_note = (f"Structure stop {_rs(struct_stop)}: {tp['structure_buffer_atr']} ATR beyond the nearest "
                           f"{what} {_rs(float(struct_lvl))} ({dist:.1f} ATR from the close).")
    atr_note = f"ATR stop {_rs(atr_stop)}: {k:g} × ATR {atr:,.2f} from the close (the stop the backtest used)."
    use_struct = (tp["stop_method"] == "structure" and struct_stop is not None
                  and tp["structure_min_atr"] <= abs(close - struct_stop) / atr <= tp["structure_max_atr"])
    if use_struct:
        plan.stop, plan.stop_method, plan.stop_note = struct_stop, "structure", struct_note
        plan.alt_stop, plan.alt_stop_note = atr_stop, atr_note
        plan.warnings.append("The structure stop differs from the backtest's ATR stop, so the historical "
                             "hit rates below are only approximate for this plan.")
    else:
        plan.stop, plan.stop_method, plan.stop_note = atr_stop, "atr", atr_note
        if tp["stop_method"] == "structure":
            plan.stop_note += " (Structure stop not used: " + (struct_note or "no support/resistance level found.") + ")"
        elif struct_stop is not None:
            plan.alt_stop, plan.alt_stop_note = struct_stop, struct_note
    risk = abs(close - plan.stop)

    # ---------------------------------------------------------------- targets
    obstacle = res if side == "long" else sup
    room = (abs(float(obstacle) - close) / risk) if _ok(obstacle) and (float(obstacle) - close) * sgn > 0 else None
    what = "resistance" if side == "long" else "support"
    if room is not None and tp["min_rr"] <= room < tp["t2_r"]:
        t1_px, t1_note = float(obstacle), f"nearest {what} ({room:.1f}R away)"
    else:
        t1_px, t1_note = close + sgn * tp["t1_r"] * risk, f"{tp['t1_r']:g} × risk"
    t2_px = close + sgn * tp["t2_r"] * risk
    min_room = tp["min_room_r"] if side == "long" else tp.get("min_room_r_short", tp["min_room_r"])
    if room is not None and room < min_room:
        plan.avoid.append(f"The nearest {what} {_rs(float(obstacle))} is only {room:.1f}R away "
                          f"(less than {min_room:g}R): little room before it may stall.")
    elif room is not None and room < tp["min_rr"]:
        plan.warnings.append(f"The nearest {what} {_rs(float(obstacle))} is {room:.1f}R away, before target 1.")

    # ---------------------------------------------------------------- size and P/L
    qty, capped = size_position(close, plan.stop, settings.risk_amount, settings.max_position_value)
    plan.qty, plan.qty_capped = qty, capped
    plan.position_value = qty * close
    plan.risk_rupees = qty * risk
    plan.risk_pct_capital = plan.risk_rupees / prof["capital"] * 100
    costs = settings["costs"]
    plan.stop_level = Level(plan.stop, -1.0, pnl_after_costs(close, plan.stop, qty, side, costs))
    plan.t1 = Level(t1_px, abs(t1_px - close) / risk, pnl_after_costs(close, t1_px, qty, side, costs), t1_note)
    plan.t2 = Level(t2_px, abs(t2_px - close) / risk, pnl_after_costs(close, t2_px, qty, side, costs),
                    f"{tp['t2_r']:g} × risk")
    if capped:
        plan.warnings.append(f"Size capped at {prof['max_position_pct']:g}% of capital "
                             f"({_rs(settings.max_position_value)}): the risk is {plan.risk_pct_capital:.2f}% "
                             f"of capital, below your {prof['risk_per_trade_pct']:g}%.")
    if qty == 0:
        plan.avoid.append("The quantity rounds to zero at your risk and size settings.")
    turn = row.get("turnover_avg_cr")
    if _ok(turn) and turn > 0 and plan.position_value > 0:
        share = plan.position_value / (float(turn) * 1e7) * 100
        if share > tp["max_turnover_pct"]:
            plan.warnings.append(f"The position is {share:.1f}% of the stock's 20-day average daily turnover "
                                 f"(₹{float(turn):,.1f} Cr): entering and exiting may move the price.")
    if side == "short" and row.get("short_possible", False):
        plan.warnings.append("Stock futures trade in fixed lots: round the quantity to a whole number of lots, "
                             "which changes the risk. Futures basis and rollover are not included.")

    # ---------------------------------------------------------------- history
    stats = {s: _setup_stats(bt_table, s) for s in (longs or shorts)}
    have = {s: v for s, v in stats.items() if v and int(v.get("trades") or 0) > 0}
    if not have:
        plan.warnings.append("No backtest results for this setup yet (run `python -m nse_research.cli backtest`).")
    else:
        # reference setup: the one with the most trades (its numbers are the most reliable)
        ref = max(have, key=lambda s: int(have[s]["trades"]))
        plan.ref_setup = ref
        st_ = have[ref]
        for lbl, lv in (("Target 1", plan.t1), ("Target 2", plan.t2)):
            s = _hit_sentence(st_, lv.r, bt["r_levels"], lbl, bt["min_trades_reliable"])
            if s:
                plan.history.append(s)
        exp, n = st_.get("expectancy_r"), int(st_["trades"])
        if _ok(exp):
            ex = f"{exp:+.3f}R (about break-even)" if abs(exp) < 0.005 else f"{exp:+.2f}R"
            plan.history.append(f"{SETUP_BY_ID[ref].name}: average result {ex} per trade after costs "
                                f"over {n} trades ({st_.get('confidence', '')}).")
        if tp["avoid_negative_expectancy"]:
            losing = [s for s, v in have.items() if _ok(v.get("expectancy_r")) and v["expectancy_r"] <= 0
                      and int(v["trades"]) >= bt["min_trades_reliable"]]
            if len(losing) == len(have):
                plan.avoid.append("The backtest of " + ", ".join(SETUP_BY_ID[s].name for s in losing)
                                  + " lost money on average ("
                                  + ", ".join(f"{have[s]['expectancy_r']:+.2f}R over {int(have[s]['trades'])} trades"
                                              for s in losing) + ").")
        if (bt.get("stop_atr") != k) and not use_struct:
            plan.warnings.append(f"The plan's stop ({k:g} ATR) differs from the backtest's ({bt['stop_atr']:g} ATR): "
                                 "the hit rates are approximate.")

    # ---------------------------------------------------------------- context
    if fund:
        n_red = int(fund.get("n_red") or 0)
        reds = fund.get("red_flags") or []
        if side == "long" and tp["avoid_red_flags"] and n_red >= tp["avoid_red_flags"]:
            plan.avoid.append(f"{n_red} fundamental red flags: " + ", ".join(reds) + ".")
        elif n_red:
            plan.warnings.append(f"Fundamental red flag{'s' if n_red > 1 else ''}: " + ", ".join(reds) + ".")
    q = plan.quadrant
    if q and side == "long" and q in ("Lagging", "Weakening"):
        plan.warnings.append(f"Its sector ({plan.sector}) is {q} against the Nifty 500.")
    if q and side == "short" and q in ("Leading", "Improving"):
        plan.warnings.append(f"Its sector ({plan.sector}) is {q}: shorting against a strong sector.")
    if q and ((side == "long" and q in ("Leading", "Improving")) or (side == "short" and q == "Lagging")):
        plan.reasons.append(f"Sector tailwind: {plan.sector} is {q}.")
    rsi = row.get("rsi")
    if _ok(rsi) and side == "long" and rsi >= settings["scanner"]["rsi_overbought"]:
        plan.warnings.append(f"RSI {rsi:.0f} is overbought: the move is stretched.")
    if _ok(rsi) and side == "short" and rsi <= settings["scanner"]["rsi_oversold"]:
        plan.warnings.append(f"RSI {rsi:.0f} is oversold: the move is stretched.")
    if row.get("stale"):
        plan.warnings.append(f"Price data is from {row.get('date')}, older than the latest market day.")

    plan.signal = "AVOID" if plan.avoid else ("BUY" if side == "long" else "SELL")
    return plan


def build_plans(scan: pd.DataFrame, settings, bt_table: pd.DataFrame | None = None,
                fund_screen: pd.DataFrame | None = None, sectors: pd.DataFrame | None = None) -> list[TradePlan]:
    """Plans for every scanner row where a backtested setup fired today."""
    if scan is None or scan.empty or "setups_today" not in scan:
        return []
    fund = ({r["symbol"]: r for r in fund_screen.to_dict("records")}
            if fund_screen is not None and not fund_screen.empty else {})
    sec = ({r["sector"]: r for r in sectors.to_dict("records")}
           if sectors is not None and not sectors.empty else {})
    out = []
    for r in scan.to_dict("records"):
        if not isinstance(r.get("setups_today"), list) or not r["setups_today"]:
            continue
        out.append(build_plan(r, settings, bt_table, fund.get(r["symbol"]), sec.get(r.get("industry"))))
    order = {"BUY": 0, "SELL": 1, "AVOID": 2}
    return sorted(out, key=lambda p: (order[p.signal], -(p.position_value or 0)))


def plans_table(plans: list[TradePlan]) -> pd.DataFrame:
    rows = []
    for p in plans:
        rows.append({
            "symbol": p.symbol, "signal": p.signal, "side": p.side,
            "setups": ", ".join(SETUP_BY_ID[s].name for s in p.setups if s in SETUP_BY_ID),
            "sector": p.sector, "sector_quadrant": p.quadrant,
            "entry_low": p.entry_low, "entry_high": p.entry_high, "last_close": p.entry,
            "stop": p.stop, "t1": p.t1.price if p.t1 else None, "t2": p.t2.price if p.t2 else None,
            "rr1": p.rr1, "rr2": p.rr2, "qty": p.qty, "position_value": p.position_value,
            "pnl_stop": p.stop_level.pnl if p.stop_level else None,
            "pnl_t1": p.t1.pnl if p.t1 else None, "pnl_t2": p.t2.pnl if p.t2 else None,
            "avoid_reasons": " | ".join(p.avoid), "warnings": len(p.warnings),
        })
    return pd.DataFrame(rows)
