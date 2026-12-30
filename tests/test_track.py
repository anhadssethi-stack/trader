"""Track record: the app's own BUY/SELL plans followed forward on real daily bars."""
from datetime import datetime

import pandas as pd
import pytest

from nse_research.plans import track


def _plan(sym="A", side="long", lo=99.0, hi=101.0, stop=95.0, t1=110.0, qty=100):
    return {"symbol": sym, "signal": "BUY" if side == "long" else "SELL", "side": side, "entry_low": lo,
            "entry_high": hi, "stop": stop, "t1": {"price": t1}, "qty": qty, "setups": ["breakout"]}


def _bars(rows, start="2026-01-05", sym="A"):
    d = pd.bdate_range(start, periods=len(rows))
    return pd.DataFrame([{"symbol": sym, "date": x, "open": o, "high": h, "low": l, "close": c}
                         for x, (o, h, l, c) in zip(d, rows)])


PLAN_DAY = pd.Timestamp("2026-01-02")    # a Friday; the bars start the next Monday


def test_not_filled_when_it_opens_outside_the_zone():
    r = track.follow(_plan(), PLAN_DAY, _bars([(103, 104, 102, 103)]), 60)
    assert r["status"] == "not filled" and "outside the entry zone" in r["note"]


def test_waiting_when_no_day_after_the_plan():
    r = track.follow(_plan(), PLAN_DAY, _bars([(100, 101, 99, 100)], start="2025-12-29"), 60)
    assert r["status"] == "waiting"


def test_target_hit():
    r = track.follow(_plan(), PLAN_DAY, _bars([(100, 103, 99, 102), (102, 111, 101, 109)]), 60)
    assert (r["status"], r["outcome"], r["exit"], r["days"]) == ("closed", "target", 110.0, 2)


def test_stop_hit_and_gap_through():
    r = track.follow(_plan(), PLAN_DAY, _bars([(100, 101, 96, 97), (97, 98, 94, 95)]), 60)
    assert (r["outcome"], r["exit"]) == ("stop", 95.0)
    g = track.follow(_plan(), PLAN_DAY, _bars([(100, 101, 96, 97), (92, 93, 90, 91)]), 60)
    assert (g["outcome"], g["exit"]) == ("stop", 92.0)                  # gapped below the stop: the open
    t = track.follow(_plan(), PLAN_DAY, _bars([(100, 101, 96, 97), (112, 113, 111, 112)]), 60)
    assert (t["outcome"], t["exit"]) == ("target", 112.0)               # gapped above target: the open


def test_stop_and_target_same_day_assumes_the_stop():
    r = track.follow(_plan(), PLAN_DAY, _bars([(100, 111, 94, 105)]), 60)
    assert (r["outcome"], r["exit"]) == ("stop", 95.0)


def test_time_exit_and_still_open():
    rows = [(100, 102, 98, 100 + i * 0.1) for i in range(5)]
    r = track.follow(_plan(), PLAN_DAY, _bars(rows), 3)
    assert (r["outcome"], r["days"], r["exit"]) == ("time", 3, pytest.approx(100.2))
    o = track.follow(_plan(), PLAN_DAY, _bars(rows), 60)
    assert o["status"] == "open" and o["days"] == 5


def test_short_plan():
    p = _plan(side="short", stop=105.0, t1=90.0)
    r = track.follow(p, PLAN_DAY, _bars([(100, 101, 95, 96), (96, 97, 89, 90)]), 60)
    assert (r["outcome"], r["exit"]) == ("target", 90.0)


def _settings():
    return {"backtest": {"max_hold_days": 60}, "costs": {}}


def test_track_record_r_pnl_benchmark_and_repeats(settings):
    px = _bars([(100, 103, 99, 102), (102, 111, 101, 109), (109, 110, 108, 109), (109, 110, 108, 109)])
    bench = pd.DataFrame({"date": pd.to_datetime(["2026-01-02", "2026-01-05", "2026-01-06"]),
                          "close": [1000.0, 1010.0, 1020.0]})
    plans = {PLAN_DAY.date(): [_plan(), {"symbol": "Z", "signal": "AVOID", "side": None}],
             pd.Timestamp("2026-01-05").date(): [_plan()],          # repeat while the first is still running
             pd.Timestamp("2026-01-07").date(): [_plan()]}          # after it closed: counted (not filled here)
    tr = track.track_record(plans, px, bench, settings)
    assert len(tr) == 2                                             # AVOID and the repeat are left out
    first = tr[tr["plan_day"] == PLAN_DAY].iloc[0]
    assert first["outcome"] == "target" and first["r"] == pytest.approx(2.0)      # (110-100)/(100-95)
    assert first["move_pct"] == pytest.approx(10.0)
    assert first["nifty_pct"] == pytest.approx(2.0)                 # 1000 (close before entry) → 1020
    assert first["vs_nifty_pp"] == pytest.approx(8.0)
    assert 0 < first["pnl"] < 1000                                  # 100 shares × ₹10, less costs
    s = track.summary(tr)
    assert s["closed"] == 1 and s["win_rate"] == 100 and s["low_confidence"]
    assert s["avg_r"] == pytest.approx(2.0) and s["beat_nifty_pct"] == 100
    txt = track.summary_text(s)
    assert "1 finished plans" in txt and "LOW CONFIDENCE" in txt


def test_summary_when_nothing_finished():
    tr = track.track_record({}, pd.DataFrame(columns=["symbol", "date", "open", "high", "low", "close"]),
                            pd.DataFrame(columns=["date", "close"]), _settings())
    s = track.summary(tr)
    assert s["closed"] == 0 and s["low_confidence"]
    assert track.summary_text(s).startswith("No plan has finished yet")


def test_confidence_flag_clears_at_30():
    tr = pd.DataFrame({"status": ["closed"] * 30, "r": [1.0] * 30, "pnl": [10.0] * 30, "move_pct": [1.0] * 30,
                       "nifty_pct": [0.5] * 30, "vs_nifty_pp": [0.5] * 30, "outcome": ["target"] * 30})
    s = track.summary(tr)
    assert not s["low_confidence"] and "LOW CONFIDENCE" not in track.summary_text(s)


def test_demo_end_to_end(tmp_path):
    from nse_research.automation.daily import run_daily
    from nse_research.data.store import Store
    from nse_research.demo import build_demo
    from nse_research.settings import load_settings
    db = tmp_path / "demo.duckdb"
    build_demo(db).close()
    s = load_settings(overrides={"data": {"db_path": str(db)}, "daily": {"report_dir": str(tmp_path / "rep")},
                                 "alerts": {"channels": {"macos": False}}})
    st = Store(db)
    run = run_daily(s, st, now=datetime(2026, 11, 29, 20, 0), fetch=False, send=False)
    tr = track.load(st, s)
    assert list(tr.columns)[:5] == ["plan_day", "symbol", "signal", "side", "status"]
    assert set(tr["status"]) <= {"waiting", "not filled", "open", "closed"}
    assert "## Track record" in run.report_path.read_text()
    st.close()


def test_split_while_a_plan_is_running(settings):
    # 1:5 split plus 3:1 bonus (factor 1/20) on the third day; the target is reached after it
    px = _bars([(100, 103, 99, 102), (102, 104, 101, 102), (5.1, 5.3, 5.0, 5.2), (5.2, 5.6, 5.2, 5.5)])
    bench = pd.DataFrame({"date": pd.to_datetime(["2026-01-02", "2026-01-08"]), "close": [1000.0, 1000.0]})
    acts = pd.DataFrame([{"symbol": "A", "ex_date": pd.Timestamp("2026-01-07"), "factor": 0.05}])
    plans = {PLAN_DAY.date(): [_plan()]}
    r = track.track_record(plans, px, bench, settings, acts).iloc[0]
    assert (r["outcome"], r["qty"], r["days"]) == ("target", 2000, 4)
    assert r["r"] == pytest.approx(2.0) and r["exit"] == pytest.approx(5.5)
    assert plans[PLAN_DAY.date()][0]["stop"] == 95.0                    # the saved plan is untouched
