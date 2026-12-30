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
    assert tj.check_exits([t], {"X": [{"close": 102, "high": 104, "low": 99}]}, [], c) == []
    al = tj.check_exits([t], {"X": [{"close": 109, "high": 111, "low": 104}]}, [], c)
    assert [a["key"] for a in al] == ["X-1:t1"] and "take profit" in al[0]["title"] and al[0]["kind"] == "trade_exit"
    # T1 doesn't fire again; T2 does, then the stop
    assert tj.check_exits([t], {"X": [{"close": 110, "high": 111, "low": 108}]}, [], c) == []
    assert [a["key"] for a in tj.check_exits([t], {"X": [{"close": 114, "high": 116, "low": 112}]}, [], c)] == ["X-1:t2"]
    assert [a["key"] for a in tj.check_exits([t], {"X": [{"close": 96, "high": 99, "low": 94}]}, [], c)] == ["X-1:stop"]
    assert t["events"] == ["t1", "t2", "stop"]


def test_exits_t2_gap_skips_t1_and_short_side(settings):
    c = settings["costs"]
    t = _t()
    assert [a["key"] for a in tj.check_exits([t], {"X": [{"close": 116, "high": 117, "low": 112}]}, [], c)] == ["X-1:t2"]
    s = _t("short")
    al = tj.check_exits([s], {"X": [{"close": 104, "high": 106, "low": 101}]}, [], c)
    assert [a["key"] for a in al] == ["X-1:stop"] and "-₹" in al[0]["detail"]


def test_exits_flip_time_and_closed(settings):
    c = settings["costs"]
    t = _t()
    al = tj.check_exits([t], {}, [{"symbol": "X", "signal": "SELL"}], c, max_days=180, today=date(2027, 6, 1))
    assert [a["key"] for a in al] == ["X-1:flip", "X-1:time"]
    assert tj.check_exits([t], {}, [{"symbol": "X", "signal": "SELL"}], c) == []      # once only
    assert tj.check_exits([_t()], {}, [{"symbol": "X", "signal": "BUY"}], c) == []   # same direction
    assert tj.check_exits([_t(status="closed")], {"X": [{"close": 90, "high": 91, "low": 89}]}, [], c) == []


def test_daily_run_sends_exit_alert_and_remembers_it(tmp_path):
    from nse_research.automation.daily import _bars_since, run_daily
    from nse_research.data.store import Store
    from nse_research.demo import build_demo
    from nse_research.settings import load_settings
    db = tmp_path / "demo.duckdb"
    build_demo(db).close()
    s = load_settings(overrides={"data": {"db_path": str(db)}, "daily": {"report_dir": str(tmp_path / "rep")},
                                 "alerts": {"channels": {"macos": False}}})
    st = Store(db)
    sym = st.universe()["symbol"].iloc[0]
    b = _bars_since(st, [{"symbol": sym, "entry_date": "2026-11-20"}], s["universe"]["series"])[sym][-1]
    tj.open_trade(s, sym, "long", b["close"] * 1.01, 10, "2026-11-20", stop=b["low"] + 0.01)   # stop was hit today
    run = run_daily(s, st, now=datetime(2026, 11, 29, 20, 0), fetch=False, send=False)
    hits = [a for a in run.alerts_new if a["kind"] == "trade_exit"]
    assert [a["key"].split(":")[1] for a in hits] == ["stop"]
    assert tj.load(s)[0]["events"] == ["stop"]
    run2 = run_daily(s, st, now=datetime(2026, 11, 30, 20, 0), fetch=False, send=False)
    assert not [a for a in run2.alerts_new if a["kind"] == "trade_exit"]
    st.close()


# ------------------------------------------------------------------ every loaded day is checked
def _bar(day, low, high, close):
    return {"date": day, "low": low, "high": high, "close": close}


def test_stop_on_a_late_loaded_day_is_caught_once(settings):
    c, t = settings["costs"], _t()
    d16, d17, d18, d21 = (_bar("2026-12-16", 97, 99, 98), _bar("2026-12-17", 94, 97, 96),
                          _bar("2026-12-18", 96, 111, 101), _bar("2026-12-21", 99, 103, 102))
    assert tj.check_exits([t], {"X": [d16]}, [], c) == []
    al = tj.check_exits([t], {"X": [d16, d17, d18, d21]}, [], c)       # 17 and 18 arrive with the 21st
    assert [a["key"] for a in al] == ["X-1:stop"]                      # T1 on the 18th came after the stop
    assert "17 Dec 2026" in al[0]["title"] and "₹94.00" in al[0]["detail"]
    assert tj.check_exits([t], {"X": [d16, d17, d18, d21]}, [], c) == []


def test_days_before_entry_are_ignored_and_target_before_stop_counts(settings):
    c = settings["costs"]
    t = _t(entry_date="2026-12-17")
    assert tj.check_exits([t], {"X": [_bar("2026-12-16", 90, 120, 98), _bar("2026-12-17", 98, 101, 100)]}, [], c) == []
    al = tj.check_exits([t], {"X": [_bar("2026-12-18", 100, 111, 109), _bar("2026-12-21", 94, 99, 96)]}, [], c)
    assert [a["key"] for a in al] == ["X-1:stop", "X-1:t1"]


# ------------------------------------------------------------------ splits and bonuses
@pytest.fixture
def bosch(tmp_path):
    """BOSCHLTD's real December 2026 prices: 1:5 split plus 3:1 bonus on 23 Dec."""
    import pandas as pd
    from nse_research.data.store import Store
    st = Store(tmp_path / "b.duckdb")
    rows = [("2026-12-08", 56000, 56500, 55800, 56300), ("2026-12-22", 56600, 57540, 54735, 54735),
            ("2026-12-23", 2815, 3275, 2765, 3270), ("2026-12-24", 3075, 3135, 2890, 2900)]
    st.upsert_prices(pd.DataFrame([{"date": pd.Timestamp(d), "symbol": "BOSCHLTD", "series": "EQ", "open": o,
                                    "high": h, "low": lo, "close": cl, "source": "nse_udiff"}
                                   for d, o, h, lo, cl in rows]))
    st.upsert_corp_actions(pd.DataFrame([{"symbol": "BOSCHLTD", "ex_date": date(2026, 12, 23), "factor": 0.05,
                                          "source": "nse_corp_file"}]))
    yield st
    st.close()


def _bosch(**kw):
    return {**_t(), "id": "B-1", "symbol": "BOSCHLTD", "entry_date": "2026-12-08", "entry_price": 56300.0, "qty": 8,
            "stop": 52188.86, "t1": 70000.0, "t2": None, **kw}


def test_open_trade_after_split_keeps_its_value_and_drops_the_false_stop(settings, bosch):
    from nse_research.automation.daily import _bars_since
    t = _bosch(events=["stop"])                                        # the false alert of 23 Dec
    adj = tj.adjusted([t], bosch, ["EQ", "BE"])
    a = adj[0]
    assert (a["qty"], a["stop"], a["t1"]) == (160, 2609.44, 3500.0) and a["entry_price"] == pytest.approx(2815)
    assert (t["qty"], t["entry_price"]) == (8, 56300.0)                # what you recorded is untouched
    tab = tj.table(adj, {"BOSCHLTD": 2900.0}, settings["costs"])
    assert tab["invested"].iloc[0] == pytest.approx(56300 * 8) and tab["move_pct"].iloc[0] == pytest.approx(3.02, abs=.01)
    bars = _bars_since(bosch, [t], ["EQ", "BE"])
    al = tj.check_exits(adj, bars, [], settings["costs"])
    assert [x["key"] for x in al] == ["B-1:split:2026-12-23"]
    assert "now 160 at ₹2,815.00" in al[0]["detail"] and "ignore it" in al[0]["detail"]
    assert t["events"] == ["split:2026-12-23"]                         # a real stop can still fire
    assert tj.check_exits(tj.adjusted([t], bosch, ["EQ"]), bars, [], settings["costs"]) == []


def test_split_leaves_other_trades_alone(bosch):
    after = _bosch(entry_date="2026-12-23", entry_price=2815.0, stop=2609.0, qty=160)
    typed_adjusted = _bosch(entry_price=2815.0, stop=2609.0, qty=160)  # broker's average price after the split
    sold_before = _bosch(status="closed", exit_date="2026-12-22", exit_price=55000.0)
    for t in (after, typed_adjusted, sold_before):
        assert tj.adjusted([t], bosch, "EQ")[0] is t
    sold_after = _bosch(status="closed", exit_date="2026-12-24", exit_price=2900.0)
    assert tj.adjusted([sold_after], bosch, "EQ")[0]["qty"] == 160
