"""Monthly momentum portfolio: ranking, rebalance changes, the forward simulation and paper trading."""
import numpy as np
import pandas as pd
import pytest

from nse_research.momentum import paper, strategy


@pytest.fixture
def pr(settings):
    p = strategy.params(settings)
    # short windows so a small synthetic history is enough
    p.update(lookback_days=60, skip_days=5, trend_dma=20, top_n=3, min_avg_turnover_cr=0.0, min_atr_pct=0.0,
             min_price=1.0)
    p["slot_value"] = p["capital"] * p["slot_pct"] / 100
    return p


def _px(drifts: dict, start="2025-01-01", n=200, end_at: dict | None = None):
    rows = []
    dates = pd.bdate_range(start, periods=n)
    for sym, g in drifts.items():
        c = 100 * np.cumprod(np.full(n, 1 + g))
        last = (end_at or {}).get(sym, n)
        for d, x in list(zip(dates, c))[:last]:
            rows.append({"symbol": sym, "date": d, "open": x, "high": x * 1.01, "low": x * 0.99, "close": x,
                         "turnover": 1e9})
    return pd.DataFrame(rows)


DRIFTS = {"A": 0.004, "B": 0.003, "C": 0.002, "D": 0.001, "E": -0.002}


def test_defaults_come_from_settings(settings):
    p = strategy.params(settings)
    assert p["top_n"] == 10 and p["lookback_days"] == 252 and p["skip_days"] == 21 and p["trend_dma"] == 200
    assert p["capital"] == settings["profile"]["capital"]
    assert p["slot_value"] == pytest.approx(500000)          # ₹50L / 10
    assert p["universe_top_n"] == settings["backtest"]["top_n"]


def test_slot_is_capped_by_max_position(settings):
    s = type(settings)({**settings, "momentum": {**settings["momentum"], "top_n": 5}})
    p = strategy.params(s)
    assert p["slot_pct"] == settings["profile"]["max_position_pct"]     # 20% asked, 10% allowed


def test_ranking_strongest_first_and_downtrend_excluded(pr):
    panel = strategy.build_panel(_px(DRIFTS), None, pr)
    r = strategy.ranking(panel, panel.dates[-1])
    assert list(r["symbol"]) == ["A", "B", "C", "D"]          # E is below its DMA
    assert r["rank"].tolist() == [1, 2, 3, 4]
    c = panel.C["A"]
    assert r["mom_pct"].iat[0] == pytest.approx((c.iat[-1 - 5] / c.iat[-1 - 60] - 1) * 100)


def test_turnover_top_list_limits_eligibility(pr):
    px = _px(DRIFTS)
    top = px[px["symbol"] != "A"][["date", "symbol"]]
    panel = strategy.build_panel(px, top, pr)
    assert "A" not in set(strategy.ranking(panel, panel.dates[-1])["symbol"])


def test_month_ends_skip_the_unfinished_month():
    d = pd.bdate_range("2026-09-01", "2026-11-27")             # 27 Nov is a Friday; 30 Nov is still to come
    assert strategy.month_ends(d) == [pd.Timestamp("2026-09-30"), pd.Timestamp("2026-10-30")]
    d2 = pd.bdate_range("2026-09-01", "2026-11-30")
    assert strategy.month_ends(d2)[-1] == pd.Timestamp("2026-11-30")


def test_pick_and_changes(pr):
    ranked = pd.DataFrame({"symbol": list("ABCDEF")})
    assert strategy.pick(ranked, ["E", "B"], pr) == ["A", "B", "C"]
    pr2 = {**pr, "keep_while_rank": 5}
    assert strategy.pick(ranked, ["E", "F"], pr2) == ["E", "A", "B"]       # E kept (rank 5), F dropped
    ch = strategy.changes(["A", "B", "C"], ["B", "X"])
    assert ch == {"buy": ["A", "C"], "sell": ["X"], "keep": ["B"]}


def test_simulate_buys_at_next_open_with_fixed_slots(pr, settings):
    panel = strategy.build_panel(_px(DRIFTS), None, pr)
    me = strategy.month_ends(panel.dates)
    start = me[3]
    res = strategy.simulate(panel, None, pr, settings["costs"], start)
    first = res["log"][0]
    nxt = panel.dates[panel.dates > start][0]
    assert first["signal_day"] == start and first["trade_day"] == nxt
    assert sorted(first["buy"]) == ["A", "B", "C"]
    t = res["holdings"].set_index("symbol")
    e = panel.O.at[nxt, "A"] * (1 + pr["slippage"])
    if "A" in t.index and t.at["A", "entry_date"] == nxt:
        assert t.at["A", "qty"] == int(pr["slot_value"] // e)
    assert len(res["holdings"]) <= pr["top_n"]
    assert res["equity"].index[0] == start and res["equity"].iat[0] == pytest.approx(pr["capital"])
    assert res["ret_pct"] > 0                                  # all three uptrend


def test_simulate_sells_a_stock_whose_data_ends(pr, settings):
    px = _px(DRIFTS, end_at={"A": 170})
    panel = strategy.build_panel(px, None, pr)
    start = [d for d in strategy.month_ends(panel.dates) if d < panel.C["A"].last_valid_index()][-1]
    res = strategy.simulate(panel, None, pr, settings["costs"], start)
    assert "A" not in set(res["holdings"]["symbol"])
    if "A" in set(res["log"][0]["buy"]):
        assert (res["trades"]["why"] == "data ended").any()


def test_current_view_lists_buys_and_sells(pr):
    panel = strategy.build_panel(_px(DRIFTS), None, pr)
    v = strategy.current(panel, pr, holdings=["E", "A"])
    assert v["target"] == ["A", "B", "C"]
    assert set(v["table"]["symbol"]) == {"A", "B", "C"}
    assert dict(zip(v["table"]["symbol"], v["table"]["action"]))["A"] == "KEEP"
    assert list(v["sells"]["symbol"]) == ["E"] and "no longer qualifies" in v["sells"]["why"].iat[0]
    assert (v["table"]["qty"] == (pr["slot_value"] // v["table"]["close"]).astype(int)).all()


def test_stats_against_benchmark():
    idx = pd.bdate_range("2025-01-01", periods=5)
    eq = pd.Series([100.0, 110, 99, 105, 120], index=idx)
    b = pd.Series([10.0, 10, 11, 11, 12], index=idx)
    s = strategy.stats(eq, b, 100.0)
    assert s["ret_pct"] == pytest.approx(20) and s["max_dd_pct"] == pytest.approx(10)
    assert s["bench_ret_pct"] == pytest.approx(20) and s["dd_now_pct"] == 0


def test_paper_start_waits_for_the_next_month_end(settings, pr):
    panel = strategy.build_panel(_px(DRIFTS, start="2026-03-02", n=195), None, pr)   # ends Fri 27 Nov 2026
    assert panel.dates[-1] == pd.Timestamp("2026-11-27")
    d = paper.start(settings, panel.dates[-1])
    assert paper.load(settings)["start_after"] == "2026-11-27" == d["start_after"]
    assert paper.first_rebalance(panel, d["start_after"]) is None          # 30 Nov hasn't happened yet
    assert paper.first_rebalance(panel, "2026-10-01") == pd.Timestamp("2026-10-30")
    paper.stop(settings)
    assert paper.load(settings) is None
