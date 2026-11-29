"""Trade journal: recording trades, P/L after costs, and exit alerts."""
from datetime import date, datetime

import pytest

from nse_research.plans.trade_plan import pnl_after_costs
from nse_research.portfolio import trades as tj


def test_open_close_delete(settings):
    t = tj.open_trade(settings, "abc", "long", 100, 50, "2026-11-30", stop=96, t1=108, t2=112, note="x")
    assert t["id"] == "ABC-2026-11-30-1" and t["status"] == "open"
    t2 = tj.open_trade(settings, "ABC", "long", 101, 10, "2026-11-30")
    assert t2["id"] == "ABC-2026-11-30-2"
    c = tj.close_trade(settings, t["id"], 108, "2026-12-05", "Target 1")
    assert c["status"] == "closed" and c["exit_price"] == 108
    with pytest.raises(ValueError):
        tj.close_trade(settings, t["id"], 110)
    assert tj.delete_trade(settings, t2["id"])
    assert [x["id"] for x in tj.load(settings)] == [t["id"]]
    assert tj.path(settings).parent == settings.path("db_path").parent


def test_open_rejects_bad_input(settings):
    for kw in ({"symbol": "", "side": "long", "entry_price": 100, "qty": 1},
               {"symbol": "A", "side": "up", "entry_price": 100, "qty": 1},
               {"symbol": "A", "side": "long", "entry_price": 0, "qty": 1},
               {"symbol": "A", "side": "long", "entry_price": 100, "qty": 0},
               {"symbol": "A", "side": "long", "entry_price": 100, "qty": 1, "stop": 105},
               {"symbol": "A", "side": "short", "entry_price": 100, "qty": 1, "stop": 95}):
        with pytest.raises(ValueError):
            tj.open_trade(settings, **kw)
    assert tj.load(settings) == []


def test_table_and_summary(settings):
    c = settings["costs"]
    a = tj.open_trade(settings, "A", "long", 100, 100, "2026-11-01", stop=95)
    b = tj.open_trade(settings, "B", "short", 200, 10, "2026-11-01", stop=210)
    tj.close_trade(settings, b["id"], 180, "2026-11-10", "Target 1")
    tab = tj.table(tj.load(settings), {"A": 110.0}, c)
    ra = tab.set_index("symbol").loc["A"]
    assert ra["pnl"] == pytest.approx(pnl_after_costs(100, 110, 100, "long", c))
    assert ra["r"] == pytest.approx(ra["pnl"] / 500) and ra["move_pct"] == pytest.approx(10)
    rb = tab.set_index("symbol").loc["B"]
    assert rb["pnl"] == pytest.approx(pnl_after_costs(200, 180, 10, "short", c)) and rb["pnl"] > 0
    assert rb["days"] == 9
    sm = tj.summary(tab)
    assert sm["open"] == 1 and sm["closed"] == 1 and sm["wins"] == 1 and sm["win_rate"] == 100
    assert sm["unrealised"] == pytest.approx(ra["pnl"]) and sm["realised"] == pytest.approx(rb["pnl"])
    assert tj.summary(tj.table([], {}, c))["open"] == 0


def _t(side="long", **kw):
    t = {"id": "X-1", "symbol": "X", "side": side, "entry_date": "2026-11-01", "entry_price": 100.0, "qty": 10,
         "stop": 95.0 if side == "long" else 105.0, "t1": 110.0 if side == "long" else 90.0,
         "t2": 115.0 if side == "long" else 85.0, "status": "open", "events": []}
    t.update(kw)
    return t


def test_exits_long(settings):
    c = settings["costs"]
    t = _t()
    assert tj.check_exits([t], {"X": {"close": 102, "high": 104, "low": 99}}, [], c) == []
    al = tj.check_exits([t], {"X": {"close": 109, "high": 111, "low": 104}}, [], c)
    assert [a["key"] for a in al] == ["X-1:t1"] and "take profit" in al[0]["title"] and al[0]["kind"] == "trade_exit"
    # T1 doesn't fire again; T2 does, then the stop
    assert tj.check_exits([t], {"X": {"close": 110, "high": 111, "low": 108}}, [], c) == []
    assert [a["key"] for a in tj.check_exits([t], {"X": {"close": 114, "high": 116, "low": 112}}, [], c)] == ["X-1:t2"]
    assert [a["key"] for a in tj.check_exits([t], {"X": {"close": 96, "high": 99, "low": 94}}, [], c)] == ["X-1:stop"]
    assert t["events"] == ["t1", "t2", "stop"]


def test_exits_t2_gap_skips_t1_and_short_side(settings):
    c = settings["costs"]
    t = _t()
    assert [a["key"] for a in tj.check_exits([t], {"X": {"close": 116, "high": 117, "low": 112}}, [], c)] == ["X-1:t2"]
    s = _t("short")
    al = tj.check_exits([s], {"X": {"close": 104, "high": 106, "low": 101}}, [], c)
    assert [a["key"] for a in al] == ["X-1:stop"] and "-₹" in al[0]["detail"]


def test_exits_flip_time_and_closed(settings):
    c = settings["costs"]
    t = _t()
    al = tj.check_exits([t], {}, [{"symbol": "X", "signal": "SELL"}], c, max_days=180, today=date(2027, 6, 1))
    assert [a["key"] for a in al] == ["X-1:flip", "X-1:time"]
    assert tj.check_exits([t], {}, [{"symbol": "X", "signal": "SELL"}], c) == []      # once only
    assert tj.check_exits([_t()], {}, [{"symbol": "X", "signal": "BUY"}], c) == []   # same direction
    assert tj.check_exits([_t(status="closed")], {"X": {"close": 90, "high": 91, "low": 89}}, [], c) == []


def test_daily_run_sends_exit_alert_and_remembers_it(tmp_path):
    from nse_research.automation.daily import _last_bars, run_daily
    from nse_research.data.store import Store
    from nse_research.demo import build_demo
    from nse_research.settings import load_settings
    db = tmp_path / "demo.duckdb"
    build_demo(db).close()
    s = load_settings(overrides={"data": {"db_path": str(db)}, "daily": {"report_dir": str(tmp_path / "rep")},
                                 "alerts": {"channels": {"macos": False}}})
    st = Store(db)
    sym = st.universe()["symbol"].iloc[0]
    b = _last_bars(st, [sym], s["universe"]["series"])[sym]
    tj.open_trade(s, sym, "long", b["close"] * 1.01, 10, "2026-11-20", stop=b["low"] + 0.01)   # stop was hit today
    run = run_daily(s, st, now=datetime(2026, 11, 29, 20, 0), fetch=False, send=False)
    hits = [a for a in run.alerts_new if a["kind"] == "trade_exit"]
    assert [a["key"].split(":")[1] for a in hits] == ["stop"]
    assert tj.load(s)[0]["events"] == ["stop"]
    run2 = run_daily(s, st, now=datetime(2026, 11, 30, 20, 0), fetch=False, send=False)
    assert not [a for a in run2.alerts_new if a["kind"] == "trade_exit"]
    st.close()
