"""Monthly scorecard: real trades, app plans and the momentum paper portfolio vs Nifty 500, by month."""
import pandas as pd
import pytest

from nse_research import scorecard as scm
from nse_research.data.store import Store


def _bench():
    d = pd.bdate_range("2026-09-01", "2026-12-10")
    # +1 point a day from 1000, so every % change can be worked out by hand
    return pd.DataFrame({"date": d, "close": [1000.0 + i for i in range(len(d))]})


def _trades():
    return pd.DataFrame([
        {"status": "closed", "symbol": "A", "entry_date": "2026-10-05", "exit_date": "2026-10-20",
         "pnl": 10000.0, "r": 1.0, "move_pct": 5.0},
        {"status": "closed", "symbol": "B", "entry_date": "2026-10-12", "exit_date": "2026-10-28",
         "pnl": -5000.0, "r": -0.5, "move_pct": -2.0},
        {"status": "closed", "symbol": "C", "entry_date": "2026-11-02", "exit_date": "2026-11-10",
         "pnl": 2500.0, "r": 0.25, "move_pct": 1.0},
        {"status": "open", "symbol": "D", "entry_date": "2026-12-01", "exit_date": None,
         "pnl": 700.0, "r": 0.1, "move_pct": 0.5},
    ])


def _track():
    return pd.DataFrame([
        {"status": "closed", "symbol": "X", "entry_date": pd.Timestamp("2026-11-03"),
         "exit_date": pd.Timestamp("2026-11-25"), "pnl": 20000.0, "r": 2.0, "move_pct": 8.0, "nifty_pct": 1.0},
        {"status": "open", "symbol": "Y", "entry_date": pd.Timestamp("2026-12-02"),
         "exit_date": pd.Timestamp("2026-12-10"), "pnl": 100.0, "r": 0.1, "move_pct": 0.2, "nifty_pct": 0.1},
        {"status": "not filled", "symbol": "Z"},
    ])


def _mom():
    d = pd.bdate_range("2026-11-30", "2026-12-10")
    eq = pd.Series([5_000_000.0 - 3000] + [5_000_000.0 + 10_000 * i for i in range(1, len(d))], index=d)
    return {"equity": eq, "capital": 5_000_000.0, "max_dd_pct": 0.1, "bench_ret_pct": 0.5,
            "trades": pd.DataFrame()}


def test_bench_months_is_month_end_to_month_end():
    bm = scm.bench_months(_bench())
    b = _bench().set_index("date")["close"]
    oct_ = b[b.index.month == 10].iat[-1] / b[b.index.month == 9].iat[-1] - 1
    assert bm[pd.Period("2026-10")] == pytest.approx(oct_ * 100)
    assert pd.Period("2026-09") not in bm.index       # no previous month-end to compare with


def test_months_count_closed_trades_by_exit_month(settings):
    sc = scm.build(settings, _trades(), _track(), None, _bench())
    m = sc["months"]
    assert list(m.index) == [pd.Period("2026-12"), pd.Period("2026-11"), pd.Period("2026-10")]   # newest first
    oc = m.loc[pd.Period("2026-10")]
    assert (oc["mine_n"], oc["mine_wins"], oc["mine_pnl"]) == (2, 1, 5000.0)
    assert oc["mine_pct_capital"] == pytest.approx(5000 / settings["profile"]["capital"] * 100)
    assert oc["mine_avg_r"] == pytest.approx(0.25)
    assert oc["plans_n"] == 0
    nv = m.loc[pd.Period("2026-11")]
    assert (nv["plans_n"], nv["plans_pnl"]) == (1, 20000.0)
    assert nv["plans_vs_nifty_pp"] == pytest.approx(7.0)
    assert m.loc[pd.Period("2026-12"), "mine_n"] == 0            # the open trade isn't in any month


def test_trade_vs_nifty_uses_its_own_days(settings):
    c = scm.closed_from_trades(_trades(), _bench())
    a = c[c["symbol"] == "A"].iloc[0]
    assert a["nifty_pct"] == pytest.approx(scm.bench_between(_bench(), "2026-10-05", "2026-10-20"))
    b = _bench().set_index("date")["close"]
    assert a["nifty_pct"] == pytest.approx((b["2026-10-20"] / b["2026-10-02"] - 1) * 100)


def test_totals_and_low_confidence(settings):
    sc = scm.build(settings, _trades(), _track(), None, _bench())
    t = sc["totals"]["mine"]
    assert (t["closed"], t["wins"], t["pnl"], t["open"], t["unrealised"]) == (3, 2, 7500.0, 1, 700.0)
    assert t["low_confidence"]                                    # 3 < 30
    assert sc["totals"]["plans"]["closed"] == 1 and sc["totals"]["plans"]["open"] == 1
    assert sc["totals"]["momentum"] == {"started": False, "months": 0, "low_confidence": True}


def test_momentum_months_mark_to_market(settings):
    sc = scm.build(settings, None, None, _mom(), _bench())
    m = sc["months"]
    assert pd.Period("2026-11") not in m.index             # formed at the 30 Nov close: not a month of its own
    dec_end = _mom()["equity"].iat[-1]
    assert m.loc[pd.Period("2026-12"), "momentum_pnl"] == pytest.approx(dec_end - 5_000_000)
    t = sc["totals"]["momentum"]
    assert t["months"] == 1 and t["low_confidence"] and t["pnl"] == pytest.approx(dec_end - 5_000_000)


def test_momentum_columns_blank_before_it_started(settings):
    sc = scm.build(settings, _trades(), None, _mom(), _bench())
    assert pd.isna(sc["months"].loc[pd.Period("2026-10"), "momentum_pnl"])
    assert pd.isna(sc["months"].loc[pd.Period("2026-11"), "momentum_pnl"])


def test_empty_everything(settings):
    sc = scm.build(settings, pd.DataFrame(), pd.DataFrame(), None, pd.DataFrame(columns=["date", "close"]))
    assert sc["months"].empty
    md = scm.markdown(sc)
    assert "no data yet" in md and "none closed yet" in md and "Not investment advice" in md


def test_markdown_month_report(settings):
    sc = scm.build(settings, _trades(), _track(), _mom(), _bench())
    md = scm.markdown(sc, "2026-11")
    assert "# Monthly scorecard: November 2026" in md
    assert "My trades: 1 closed" in md and "App plans: 1 closed" in md
    assert "LOW CONFIDENCE" in md
    assert "| Nov 2026 |" in md and "| Oct 2026 |" in md


def test_write_month_report_once(settings, tmp_path):
    from nse_research.data.sources.base import INDEX_COLS, PRICE_COLS
    from nse_research.portfolio import trades as tj
    st = Store(settings.path("db_path"))
    b = _bench()
    st.upsert_index(b.assign(date=b["date"].dt.date, index_name=settings["benchmark"]["index_name"], open=b["close"],
                             high=b["close"], low=b["close"], source="nse_index_close")[INDEX_COLS])
    st.upsert_prices(pd.DataFrame([{"date": pd.Timestamp("2026-12-10").date(), "symbol": "A", "series": "EQ",
                                    "isin": None, "open": 110, "high": 111, "low": 109, "close": 110,
                                    "prev_close": 109, "volume": 1e5, "turnover": 1.1e7, "trades": 1,
                                    "source": "nse_udiff"}])[PRICE_COLS])
    t = tj.open_trade(settings, "A", "long", 100.0, 100, "2026-11-03", stop=95)
    tj.close_trade(settings, t["id"], 110.0, "2026-11-20", "Target 1")
    out = tmp_path / "reports"
    p = scm.write_month_report(settings, st, out)           # latest price day is in Dec → November is complete
    assert p is not None and p.name == "scorecard-2026-11.md"
    text = p.read_text()
    assert "November 2026" in text and "My trades: 1 closed" in text
    assert scm.write_month_report(settings, st, out) is None  # only once per month
    st.close()
