"""Phase 5: forward scenarios, alert rules, notifications and the daily run."""
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from nse_research.alerts import notify, rules
from nse_research.automation.daily import expected_price_day, run_daily
from nse_research.scenarios.forward import (trend_scenarios, trend_state, valuation_scenarios,
                                            views_table, vs_plan)
from nse_research.settings import load_settings


@pytest.fixture
def scfg(settings):
    return settings["scenarios"]


# ------------------------------------------------------------------ scenarios

def _series(rets, start="2015-01-01"):
    idx = pd.bdate_range(start, periods=len(rets) + 1)
    return pd.Series(100 * np.cumprod(np.r_[1.0, 1 + np.asarray(rets)]), index=idx)


def test_trend_state():
    up = _series(np.full(300, 0.002))
    assert trend_state(up).iloc[-1] == "uptrend"
    down = _series(np.full(300, -0.002))
    assert trend_state(down).iloc[-1] == "downtrend"
    assert pd.isna(trend_state(up).iloc[10])


def test_trend_scenarios_percentiles(scfg):
    rng = np.random.default_rng(0)
    s = _series(rng.normal(0.0005, 0.015, 2500))
    v = trend_scenarios(s, scfg)
    assert v.available and [c.name for c in v.cases] == ["bull", "base", "bear"]
    bull, base, bear = (v.case(n).ret_pct for n in ("bull", "base", "bear"))
    assert bear < base < bull
    # base is the median forward return over the same horizon (checked by hand here on all days
    # in today's state)
    h = scfg["horizon_days"]
    st = trend_state(s)
    fwd = (s.shift(-h) / s - 1) * 100
    same = fwd[(st == st.iloc[-1]) & fwd.notna()]
    used = same if len(same) >= scfg["min_samples"] else fwd[st.notna() & fwd.notna()]
    assert base == pytest.approx(used.median())
    assert v.case("base").price == pytest.approx(s.iloc[-1] * (1 + base / 100))
    assert any("percentile" in x for x in v.lines)


def test_trend_scenarios_short_history(scfg):
    v = trend_scenarios(_series(np.full(100, 0.001)), scfg)
    assert not v.available and "Needs at least" in v.lines[0]


def test_trend_scenarios_falls_back_to_all_days(scfg):
    # long downtrend then a short recent uptrend: too few past "uptrend" days
    s = _series(np.r_[np.full(1500, -0.0008), np.full(120, 0.006)])
    v = trend_scenarios(s, {**scfg, "min_samples": 10_000})
    assert v.available and any("all days are used" in x for x in v.lines)


def test_valuation_scenarios(scfg):
    fund = {"pe": 20.0, "sector_pe_median": 25.0, "profit_cagr_3y": 12.0, "price": 100.0, "peer_group": "IT"}
    v = valuation_scenarios(fund, 100.0, scfg)
    base, bull, bear = v.case("base"), v.case("bull"), v.case("bear")
    assert base.ret_pct == pytest.approx(12.0)                         # P/E unchanged
    assert bull.ret_pct == pytest.approx((1.22 * 25 / 20 - 1) * 100)   # +10pp growth, P/E to median
    assert bear.ret_pct == pytest.approx(2.0)                          # -10pp growth, P/E stays (median higher)
    assert bull.price == pytest.approx(100 * (1 + bull.ret_pct / 100))


def test_valuation_without_median_and_clipping(scfg):
    v = valuation_scenarios({"pe": 10.0, "profit_cagr_3y": 120.0}, 50.0, scfg)
    assert v.case("base").ret_pct == pytest.approx(scfg["growth_cap_pct"])   # clipped
    assert any("clipped" in x for x in v.lines)
    assert v.case("bear").ret_pct == pytest.approx(((1 + 0.30) * 0.85 - 1) * 100)


def test_valuation_not_available(scfg):
    assert not valuation_scenarios(None, 100, scfg).available
    assert not valuation_scenarios({"pe": -5, "profit_cagr_3y": 10}, 100, scfg).available
    assert not valuation_scenarios({"pe": 15, "profit_cagr_3y": None, "profit_cagr_5y": None}, 100, scfg).available


def test_vs_plan_and_table(scfg, settings):
    from nse_research.plans.trade_plan import build_plan
    rng = np.random.default_rng(1)
    s = _series(rng.normal(0.0005, 0.015, 2500))
    v = trend_scenarios(s, scfg)
    close = float(s.iloc[-1])
    p = build_plan({"symbol": "X", "close": close, "atr": close * 0.02, "setups_today": ["L_breakout_long"],
                    "support": None, "resistance": None}, settings)
    lines = vs_plan(v, p)
    assert len(lines) == 3 and all(x.startswith("If the price follows the") for x in lines)
    t = views_table([v])
    assert list(t["case"]) == ["bull", "base", "bear"]


# ------------------------------------------------------------------ alert rules

def _plan(sym, sig):
    return {"symbol": sym, "signal": sig, "entry_low": 99.0, "entry_high": 101.0, "stop": 95.0,
            "t1": {"price": 110.0}, "qty": 100, "setups": ["L_breakout_long"], "history": ["hit 2R 35% over 100"]}


def test_new_signals():
    today = [_plan("A", "BUY"), _plan("B", "BUY"), _plan("C", "AVOID"), _plan("D", "SELL")]
    prev = [_plan("A", "BUY"), _plan("D", "AVOID")]
    al = rules.new_signals(today, prev)
    assert {a["key"] for a in al} == {"B:BUY", "D:SELL"}
    assert "stop ₹95.00" in al[0]["detail"]
    pa = rules.new_signals(today, prev, paper_only=True)
    assert [a["key"] for a in pa] == [a["key"] for a in al]
    assert pa[0]["title"].startswith("Paper BUY") and "PAPER ONLY" in pa[0]["detail"]


def test_price_levels_fire_on_the_cross_only():
    wl = [{"symbol": "abc", "above": 100, "below": 80, "note": "breakout"}]
    crossed = pd.DataFrame([{"symbol": "ABC", "close": 101.0, "prev_close": 99.0}])
    stayed = pd.DataFrame([{"symbol": "ABC", "close": 102.0, "prev_close": 101.0}])
    fell = pd.DataFrame([{"symbol": "ABC", "close": 79.0, "prev_close": 81.0}])
    assert [a["key"] for a in rules.price_levels(wl, crossed)] == ["ABC:above:100"]
    assert rules.price_levels(wl, stayed) == []
    assert [a["key"] for a in rules.price_levels(wl, fell)] == ["ABC:below:80"]
    assert rules.price_levels([], crossed) == []


def test_sector_turns():
    t = pd.DataFrame([
        {"sector": "IT", "quadrant": "Leading", "quadrant_prev": "Improving", "rs_rank_now": 2, "rs_momentum": 1, "rank": 1},
        {"sector": "Metals", "quadrant": "Weakening", "quadrant_prev": "Leading", "rs_rank_now": 1, "rs_momentum": -1, "rank": 2},
        {"sector": "Power", "quadrant": "Lagging", "quadrant_prev": "Weakening", "rs_rank_now": -1, "rs_momentum": -1, "rank": 3},
        {"sector": "Auto", "quadrant": "Lagging", "quadrant_prev": "Lagging", "rs_rank_now": -1, "rs_momentum": -1, "rank": 4},
    ])
    keys = {a["key"] for a in rules.sector_turns(t)}
    assert keys == {"IT:Improving>Leading", "Metals:Leading>Weakening"}


def test_investor_deals():
    d = pd.DataFrame([
        {"date": "2026-11-27", "symbol": "X", "kind": "bulk", "client": "ASHISH KACHOLIA", "known_investor": "Ashish Kacholia",
         "side": "BUY", "qty": 1e5, "price": 100.0, "value_cr": 1.0},
        {"date": "2026-11-27", "symbol": "Y", "kind": "bulk", "client": "SOMEONE", "known_investor": None,
         "side": "BUY", "qty": 1e5, "price": 100.0, "value_cr": 1.0},
        {"date": "2026-11-26", "symbol": "Z", "kind": "block", "client": "KACHOLIA", "known_investor": "Ashish Kacholia",
         "side": "SELL", "qty": 1e5, "price": 100.0, "value_cr": 1.0},
    ])
    al = rules.investor_deals(d, date(2026, 11, 27))
    assert len(al) == 1 and al[0]["symbol"] == "X" and "Ashish Kacholia buy X" == al[0]["title"]


def test_run_problems_and_filter():
    steps = [{"name": "prices", "status": "failed", "message": "timeout"}, {"name": "scan", "status": "ok"}]
    al = rules.run_problems(steps, date(2026, 11, 26), date(2026, 11, 27))
    assert {a["key"] for a in al} == {"step:prices", "stale"}
    assert rules.filter_kinds(al, {"run_problem": False}) == []


def test_expected_price_day():
    assert expected_price_day(datetime(2026, 11, 27, 19, 45)) == date(2026, 11, 27)   # Friday evening
    assert expected_price_day(datetime(2026, 11, 27, 9, 0)) == date(2026, 11, 26)     # Friday morning
    assert expected_price_day(datetime(2026, 11, 29, 12, 0)) == date(2026, 11, 27)    # Sunday


# ------------------------------------------------------------------ notify

def test_digest_orders_and_truncates():
    al = [rules.alert("sector_turn", "a", "IT: Improving → Leading"),
          rules.alert("run_problem", "b", "Daily run: 'prices' failed"),
          rules.alert("new_signal", "c", "BUY X", "detail")]
    subj, body = notify.digest(al, date(2026, 11, 27), max_items=2)
    assert subj == "NSE Research 2026-11-27: 3 alerts"
    lines = [x for x in body.splitlines() if x.startswith("- ")]
    assert lines == ["- Daily run: 'prices' failed", "- BUY X"]
    assert "1 more" in body and "SEBI" in body


def test_send_skips_unconfigured_channels(monkeypatch):
    monkeypatch.delenv("NSE_ALERT_SMTP_PASSWORD", raising=False)
    cfg = {"channels": {"macos": False, "email": True, "telegram": True},
           "email": {"smtp_host": "", "password_env": "NSE_ALERT_SMTP_PASSWORD"},
           "telegram": {"chat_id": "", "token_env": "NSE_ALERT_TELEGRAM_TOKEN"}}
    out = notify.send([rules.alert("run_problem", "t", "Test")], date(2026, 11, 27), cfg)
    assert out["email"].startswith("skipped") and out["telegram"].startswith("skipped")
    assert notify.send([], date(2026, 11, 27), cfg) == {}


def test_send_email_uses_env_password(monkeypatch):
    sent = {}

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            sent["host"] = (host, port)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def starttls(self):
            sent["tls"] = True

        def login(self, user, pw):
            sent["login"] = (user, pw)

        def send_message(self, msg):
            sent["subject"] = msg["Subject"]

    monkeypatch.setattr(notify.smtplib, "SMTP", FakeSMTP)
    monkeypatch.setenv("MY_PW", "secret")
    r = notify.send_email({"smtp_host": "smtp.example.com", "user": "me@example.com", "to": "me@example.com",
                           "password_env": "MY_PW"}, "S", "B")
    assert r == "sent" and sent["login"] == ("me@example.com", "secret") and sent["tls"]


# ------------------------------------------------------------------ the daily run, end to end on the demo DB

def test_daily_run_on_demo(tmp_path):
    from nse_research.data.store import Store
    from nse_research.demo import build_demo
    db = tmp_path / "demo.duckdb"
    build_demo(db).close()
    s = load_settings(overrides={"data": {"db_path": str(db)}, "daily": {"report_dir": str(tmp_path / "rep")},
                                 "alerts": {"channels": {"macos": False}}})
    st = Store(db)
    run = run_daily(s, st, now=datetime(2026, 11, 29, 20, 0), fetch=False, send=False)
    names = [x.name for x in run.steps]
    assert names == ["scan", "sectors", "trade plans", "learned monthly list", "alerts", "scorecard", "report"]
    assert run.status == "ok", run.summary()
    assert next(x for x in run.steps if x.name == "scorecard").status == "ok"
    assert run.report_path.exists() and "SEBI" in run.report_path.read_text()
    assert "BUY and SELL plans (paper only)" in run.report_path.read_text()
    assert len(st.runs()) == 1
    day, saved = st.plans_on()
    assert len(saved) == len(run.plans) > 0
    n_new = len(run.alerts_new)
    # a second run the same day raises no duplicate alerts
    run2 = run_daily(s, st, now=datetime(2026, 11, 29, 20, 5), fetch=False, send=False)
    assert run2.alerts_new == [] and len(st.alerts()) == n_new
    st.close()


def test_daily_run_keeps_going_when_a_step_fails(tmp_path, monkeypatch):
    from nse_research.data.store import Store
    from nse_research.demo import build_demo
    import nse_research.scanner.engine as eng
    db = tmp_path / "demo.duckdb"
    build_demo(db).close()
    s = load_settings(overrides={"data": {"db_path": str(db)}, "daily": {"report_dir": str(tmp_path / "rep")}})
    st = Store(db)
    st.con.execute("DELETE FROM scan_results")

    def boom(*a, **k):
        raise RuntimeError("scanner exploded")
    monkeypatch.setattr(eng, "run_scan", boom)
    run = run_daily(s, st, now=datetime(2026, 11, 29, 20, 0), fetch=False, send=False)
    status = {x.name: x.status for x in run.steps}
    assert status["scan"] == "failed" and status["trade plans"] == "skipped"
    assert status["sectors"] == "ok" and status["report"] == "ok"
    assert run.status == "partial"
    assert any(a["key"] == "step:scan" for a in run.alerts_new)
    st.close()
