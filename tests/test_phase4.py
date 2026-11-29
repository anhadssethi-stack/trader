"""Phase 4: sector rotation and trade plans."""
import numpy as np
import pandas as pd
import pytest

from nse_research.plans.trade_plan import (build_plan, build_plans, plans_table,
                                           pnl_after_costs, size_position)
from nse_research.sectors import rotation
from nse_research.settings import load_settings


# ------------------------------------------------------------------ sector rotation

def test_quadrant():
    assert rotation.quadrant(2, 1) == "Leading"
    assert rotation.quadrant(2, -1) == "Weakening"
    assert rotation.quadrant(-2, -1) == "Lagging"
    assert rotation.quadrant(-2, 1) == "Improving"
    assert rotation.quadrant(0, 0) == "Lagging"
    assert rotation.quadrant(float("nan"), 1) is None
    assert rotation.quadrant(None, 1) is None


def _universe(n_days=300):
    """Three sectors of three stocks: UP rises faster than the benchmark and is
    accelerating, FLAT tracks it, DOWN falls at a growing rate."""
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    t = np.arange(n_days)
    bench = pd.Series(100 * 1.0003 ** t, index=dates)
    cols, sectors = {}, {}
    for i in range(3):
        # UP: flat for the first half, then +0.3%/day (RS rising)
        up = np.where(t < n_days // 2, 1.0003 ** t, 1.0003 ** (n_days // 2) * 1.003 ** (t - n_days // 2))
        cols[f"UP{i}"] = 100 * up * (1 + 0.001 * i)
        sectors[f"UP{i}"] = "Up"
        cols[f"FL{i}"] = 100 * 1.0003 ** t * (1 + 0.001 * i)
        sectors[f"FL{i}"] = "Flat"
        # DOWN: falling, and falling faster in the second half (RS momentum < 0)
        dn = np.where(t < n_days // 2, 0.999 ** t, 0.999 ** (n_days // 2) * 0.997 ** (t - n_days // 2))
        cols[f"DN{i}"] = 100 * dn * (1 + 0.001 * i)
        sectors[f"DN{i}"] = "Down"
    cols["LONE"] = 100 * 1.001 ** t       # a one-stock sector is dropped (min_members 3)
    sectors["LONE"] = "Tiny"
    return pd.DataFrame(cols, index=dates), pd.Series(sectors), bench


def test_sector_index_equal_weight_and_bad_ticks(settings):
    dates = pd.bdate_range("2024-01-01", periods=4)
    closes = pd.DataFrame({"A": [100, 110, 110, 110], "B": [100, 100, 300, 300]}, index=dates, dtype=float)
    idx = rotation.sector_index(closes, pd.Series({"A": "X", "B": "X"}), max_move_pct=40)
    # day 1: A +10%, B 0% → +5%; day 2: B +200% is a bad tick and left out, A 0% → 0%
    assert idx["X"].iloc[0] == pytest.approx(105.0)
    assert idx["X"].iloc[1] == pytest.approx(105.0)


def test_compute_ranks_and_quadrants(settings):
    closes, sectors, bench = _universe()
    v = rotation.compute(closes, sectors, bench, settings["sectors"])
    t = v.table.set_index("sector")
    assert "Tiny" not in t.index
    assert list(v.table["sector"]) == ["Up", "Flat", "Down"]
    assert list(v.table["rank"]) == [1, 2, 3]
    assert t.loc["Up", "quadrant"] == "Leading" and t.loc["Up", "rising"]
    assert t.loc["Up", "rs_rank_now"] > 0 and t.loc["Up", "rs_momentum"] > 0
    assert abs(t.loc["Flat", "rs_rank_now"]) < 0.5
    assert t.loc["Down", "quadrant"] == "Lagging" and not t.loc["Down", "rising"]
    # RS = sector return - benchmark return over the same window
    n = settings["sectors"]["rank_by"]
    b_ret = (bench.iloc[-1] / bench.iloc[-1 - n] - 1) * 100
    assert t.loc["Up", f"rs_{n}"] == pytest.approx(t.loc["Up", f"ret_{n}"] - b_ret)
    # breadth: every rising stock is above its 50 DMA, every falling one below
    assert t.loc["Up", "breadth_50"] == 100 and t.loc["Down", "breadth_50"] == 0
    lines = rotation.reasons(v.table.iloc[0], settings["sectors"])
    assert any("Leading" in s for s in lines) and any("50 DMA" in s for s in lines)
    top = rotation.strongest_stocks(v, "Up", settings["sectors"])
    assert set(top["symbol"]) == {"UP0", "UP1", "UP2"}
    assert rotation.strongest_stocks(v, "Down", settings["sectors"]).empty


def test_compute_empty(settings):
    v = rotation.compute(pd.DataFrame(), pd.Series(dtype=object), pd.Series(dtype=float), settings["sectors"])
    assert v.table.empty and v.as_of is None


# ------------------------------------------------------------------ sizing and P/L

def test_size_position_risk_and_cap():
    # risk ₹1,00,000, ₹10 per share → 10,000 shares; cap ₹5,00,000 at ₹100 → 5,000
    assert size_position(100, 90, 100_000, 500_000) == (5000, True)
    # stop 25% away: 4,000 by risk, below the cap
    assert size_position(100, 75, 100_000, 500_000) == (4000, False)
    # short: stop above entry works the same way
    assert size_position(100, 125, 100_000, 500_000) == (4000, False)
    assert size_position(100, 100, 100_000, 500_000) == (0, False)


def test_pnl_after_costs(settings):
    c = settings["costs"]
    win = pnl_after_costs(100, 110, 100, "long", c)
    assert 0 < win < 1000                       # gross ₹1,000 less costs
    loss = pnl_after_costs(100, 90, 100, "long", c)
    assert loss < -1000
    short_win = pnl_after_costs(100, 90, 100, "short", c)
    assert 0 < short_win < 1000
    assert pnl_after_costs(100, 110, 0, "long", c) == 0


# ------------------------------------------------------------------ trade plans

def _row(**kw):
    r = {"symbol": "ABC", "close": 100.0, "atr": 2.0, "support": 95.0, "resistance": 120.0,
         "setups_today": ["L_breakout_long"], "short_possible": True, "turnover_avg_cr": 500.0,
         "rsi": 60.0, "industry": "Up"}
    r.update(kw)
    return r


def _bt(setup="L_breakout_long", trades=120, exp=0.15):
    return pd.DataFrame([{"setup": setup, "trades": trades, "expectancy_r": exp, "confidence": "ok",
                          "hit_1r_pct": 55.0, "hit_1r_ci": (50, 60), "hit_2r_pct": 35.0,
                          "hit_2r_ci": (30, 40), "hit_3r_pct": 22.0, "hit_3r_ci": (18, 27)}])


def test_buy_plan_levels_and_history(settings):
    p = build_plan(_row(), settings, _bt())
    assert p.signal == "BUY" and p.side == "long"
    assert p.stop == pytest.approx(96.0)                      # 100 - 2 × ATR 2
    assert p.entry_low == pytest.approx(99.5) and p.entry_high == pytest.approx(100.5)
    # resistance 120 is 5R away (≥ t2_r) → T1 = 2R = 108, T2 = 3R = 112
    assert p.t1.price == pytest.approx(108) and p.t2.price == pytest.approx(112)
    assert p.rr1 == pytest.approx(2) and p.rr2 == pytest.approx(3)
    assert p.qty == 5000 and p.qty_capped                     # ₹5L cap binds before ₹1L risk
    assert p.position_value == pytest.approx(500_000)
    assert p.stop_level.pnl < -20_000 and p.t1.pnl > 0 and p.t2.pnl > p.t1.pnl
    assert any("historically reached 2R before its stop 35% of the time over 120 trades" in h
               for h in p.history)
    assert not any("LOW CONFIDENCE" in h for h in p.history)
    assert any("capped" in w for w in p.warnings)


def test_low_confidence_label(settings):
    p = build_plan(_row(), settings, _bt(trades=12))
    assert any("LOW CONFIDENCE" in h for h in p.history)
    assert not any("% chance" in h for h in p.history)


def test_target1_at_resistance(settings):
    p = build_plan(_row(resistance=107.0), settings, _bt())  # 1.75R away: between min_rr and t2_r
    assert p.t1.price == pytest.approx(107) and "resistance" in p.t1.note
    assert p.signal == "BUY"


def test_avoid_little_room(settings):
    p = build_plan(_row(resistance=102.0), settings, _bt())  # 0.5R away
    assert p.signal == "AVOID" and any("little room" in a for a in p.avoid)


def test_min_room_long_vs_short(settings):
    # 1.25R of room (risk 4): under the long threshold (1.5R), over the short one (1.0R)
    p = build_plan(_row(resistance=105.0), settings, _bt())
    assert p.signal == "AVOID" and any("less than 1.5R" in a for a in p.avoid)
    s = build_plan(_row(setups_today=["S_breakdown_long"], support=95.0), settings, _bt("S_breakdown_long"))
    assert s.signal == "SELL" and not any("little room" in a for a in s.avoid)


def test_avoid_short_not_in_fo(settings):
    p = build_plan(_row(setups_today=["S_breakdown_long"], short_possible=False, support=80.0),
                   settings, _bt("S_breakdown_long"))
    assert p.signal == "AVOID" and any("not in F&O" in a for a in p.avoid)
    assert not any("fixed lots" in w for w in p.warnings)
    ok = build_plan(_row(setups_today=["S_breakdown_long"], support=80.0), settings, _bt("S_breakdown_long"))
    assert ok.signal == "SELL" and ok.stop == pytest.approx(104) and ok.t1.price == pytest.approx(92)
    assert any("fixed lots" in w for w in ok.warnings)


def test_avoid_conflict_and_no_setup(settings):
    p = build_plan(_row(setups_today=["L_breakout_long", "S_breakdown_long"]), settings, _bt())
    assert p.signal == "AVOID" and any("conflict" in a for a in p.avoid)
    p = build_plan(_row(setups_today=[]), settings, _bt())
    assert p.signal == "AVOID" and p.stop is None


def test_avoid_negative_expectancy_only_when_reliable(settings):
    p = build_plan(_row(), settings, _bt(exp=-0.2, trades=200))
    assert p.signal == "AVOID" and any("lost money" in a for a in p.avoid)
    p = build_plan(_row(), settings, _bt(exp=-0.2, trades=10))   # too few trades to judge
    assert p.signal == "BUY"


def test_avoid_red_flags_and_sector_warning(settings):
    fund = {"n_red": 3, "red_flags": ["a", "b", "c"]}
    p = build_plan(_row(), settings, _bt(), fund=fund)
    assert p.signal == "AVOID" and any("red flags" in a for a in p.avoid)
    p = build_plan(_row(), settings, _bt(), sector={"sector": "Down", "quadrant": "Lagging"})
    assert p.signal == "BUY" and any("Lagging" in w for w in p.warnings)


def test_structure_stop(tmp_path):
    s = load_settings(overrides={"data": {"db_path": str(tmp_path / "t.duckdb")},
                                 "trade_plan": {"stop_method": "structure"}, "backtest": {"stop_atr": 2.0}})
    p = build_plan(_row(support=95.0), s, _bt())   # 95 - 0.25×2 = 94.5, 2.75 ATR away
    assert p.stop_method == "structure" and p.stop == pytest.approx(94.5)
    assert p.alt_stop == pytest.approx(96.0)
    p = build_plan(_row(support=99.5), s, _bt())   # 99.0 is 0.5 ATR away: too tight → ATR stop
    assert p.stop_method == "atr" and p.stop == pytest.approx(96.0)


def test_build_plans_and_table(settings):
    scan = pd.DataFrame([_row(symbol="A"), _row(symbol="B", resistance=101.0),
                         _row(symbol="C", setups_today=[])])
    plans = build_plans(scan, settings, _bt())
    assert [p.symbol for p in plans] == ["A", "B"]           # BUY first, then AVOID; C has no setup
    t = plans_table(plans)
    assert list(t["signal"]) == ["BUY", "AVOID"]
    assert {"entry_low", "stop", "t1", "t2", "qty", "pnl_stop", "pnl_t1"} <= set(t.columns)
