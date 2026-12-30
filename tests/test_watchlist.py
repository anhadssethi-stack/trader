"""Watch list (price alerts) kept in data/watchlist.yaml and edited from the app."""
from datetime import datetime

import pytest

from nse_research.alerts import watchlist as wl
from nse_research.settings import load_settings


def test_add_replace_remove(settings):
    assert wl.load_file(settings) == []
    wl.add(settings, "reliance", above=3100, note="breakout")
    wl.add(settings, "TCS", below=3500)
    wl.add(settings, "RELIANCE", above=3200, below=2800)          # replaces, does not duplicate
    got = {e["symbol"]: e for e in wl.load_file(settings)}
    assert set(got) == {"RELIANCE", "TCS"}
    assert got["RELIANCE"]["above"] == 3200 and got["RELIANCE"]["below"] == 2800
    assert "note" not in got["RELIANCE"] and "above" not in got["TCS"]
    assert wl.path(settings).parent == settings.path("db_path").parent
    assert wl.remove(settings, ["tcs"]) == 1
    assert [e["symbol"] for e in wl.load_file(settings)] == ["RELIANCE"]


def test_add_rejects_bad_levels(settings):
    with pytest.raises(ValueError):
        wl.add(settings, "ABC")                                   # no level
    with pytest.raises(ValueError):
        wl.add(settings, "ABC", above=90, below=100)              # above under below
    with pytest.raises(ValueError):
        wl.add(settings, "", above=10)
    assert wl.load_file(settings) == []


def test_load_merges_settings_list(tmp_path):
    s = load_settings(overrides={"data": {"db_path": str(tmp_path / "t.duckdb")},
                                 "alerts": {"watchlist": [{"symbol": "INFY", "below": 1400}]}})
    wl.add(s, "ABC", above=10)
    assert [e["symbol"] for e in wl.load(s)] == ["ABC", "INFY"]
    assert [e["symbol"] for e in wl.from_settings(s)] == ["INFY"]


def test_plan_levels_long_and_short():
    buy = {"symbol": "A", "signal": "BUY", "side": "long", "stop": 96.0, "t1": {"price": 108.0}}
    assert wl.plan_levels(buy) == {"symbol": "A", "above": 108.0, "below": 96.0,
                                   "note": "BUY plan: stop 96.00, target 1 108.00"}
    sell = {"symbol": "B", "signal": "SELL", "side": "short", "stop": 104.0, "t1": {"price": 92.0}}
    lv = wl.plan_levels(sell)
    assert lv["above"] == 104.0 and lv["below"] == 92.0
    with pytest.raises(ValueError):
        wl.plan_levels({"symbol": "C", "signal": "AVOID", "stop": None, "t1": None})


def test_plan_levels_on_a_real_plan(settings):
    from nse_research.plans.trade_plan import build_plan
    from tests.test_phase4 import _bt, _row
    p = build_plan(_row(), settings, _bt())
    e = wl.add(settings, **wl.plan_levels(p))
    assert e["above"] == pytest.approx(108) and e["below"] == pytest.approx(96)


def test_daily_run_uses_the_app_watchlist(tmp_path):
    from nse_research.automation.daily import _raw_closes, run_daily
    from nse_research.data.store import Store
    from nse_research.demo import build_demo
    db = tmp_path / "demo.duckdb"
    build_demo(db).close()
    s = load_settings(overrides={"data": {"db_path": str(db)}, "daily": {"report_dir": str(tmp_path / "rep")},
                                 "alerts": {"channels": {"macos": False}}})
    st = Store(db)
    sym = st.universe()["symbol"].iloc[0]
    c = _raw_closes(st, [sym], s["universe"]["series"]).set_index("symbol").loc[sym]
    now, prev = float(c["close"]), float(c["prev_close"])
    mid = (now + prev) / 2
    if now > prev:
        wl.add(s, sym, above=mid)
    else:
        wl.add(s, sym, below=mid)
    run = run_daily(s, st, now=datetime(2026, 11, 29, 20, 0), fetch=False, send=False)
    hits = [a for a in run.alerts_new if a["kind"] == "price_level"]
    assert [a["symbol"] for a in hits] == [sym]
    st.close()


def test_levels_set_before_a_split_move_with_it():
    import pandas as pd
    acts = pd.DataFrame([{"symbol": "A", "ex_date": pd.Timestamp("2026-12-23"), "factor": 0.05}])
    old, new, undated = ({"symbol": "A", "below": 50000.0, "added": d} for d in ("2026-12-01", "2026-12-23", "settings"))
    out = wl.in_todays_terms([old, new, undated], acts)
    assert [e["below"] for e in out] == [2500.0, 50000.0, 50000.0]
