"""The learned monthly list: the learner, no look-ahead, the bad-data guard, saved lists and paper trading."""
import numpy as np
import pandas as pd
import pytest

from nse_research.automation import daily
from nse_research.data.store import Store
from nse_research.momentum import learned, paper, strategy

SMALL = {"trees": 20, "min_leaf": 5}


def test_trees_find_a_planted_pattern_and_repeat_exactly():
    r = np.random.default_rng(0)
    X = r.normal(size=(6000, 6))
    X[r.random(X.shape) < 0.05] = np.nan
    signal = np.where(np.nan_to_num(X[:, 2]) > 0, 0.5, -0.5)
    y = signal + r.normal(size=6000)
    a = learned.Trees(seed=3).fit(X[:5000], y[:5000]).predict(X[5000:])
    assert np.corrcoef(a, signal[5000:])[0, 1] > 0.9
    assert (a == learned.Trees(seed=3).fit(X[:5000], y[:5000]).predict(X[5000:])).all()


def _table(months=40, n=30, seed=0):
    """A made-up monthly table where input `x` predicts the outcome."""
    r = np.random.default_rng(seed)
    ends = pd.date_range("2023-01-31", periods=months, freq="BME")
    M = pd.concat([pd.DataFrame({"symbol": [f"S{i}" for i in range(n)], "date": d, "close": 100.0, "clean": True,
                                 "x": r.normal(size=n), "mom12_1": 0.1, "dist200": 1.0}) for d in ends],
                  ignore_index=True)
    M["y"] = M["fwd"] = 0.05 * np.sign(M["x"])
    nxt = {a: b + pd.offsets.BDay(1) for a, b in zip(ends[:-1], ends[1:])}
    M["known"] = M["date"].map(nxt)
    M.loc[M["known"].isna(), ["y", "fwd"]] = np.nan
    return M, ends


def test_rank_day_learns_and_ignores_outcomes_not_known_by_the_quarter_start():
    M, ends = _table()
    day = ends[-1]                                   # 30 Apr 2026: trained at 1 Apr
    a, info = learned.rank_day(M, day, seeds=(1, 2), **SMALL)
    top = M[M["date"] == day].set_index("symbol")["x"]
    assert (top[a["symbol"].head(5)] > 0).all() and a["rank"].tolist() == list(range(1, 31))
    assert info["trained_before"] == "2026-04-01"
    late = M["known"] >= "2026-04-01"
    assert late.any()
    M2 = M.copy()
    M2.loc[late, "y"] = -5.0                         # rewriting them must change nothing
    b, _ = learned.rank_day(M2, day, seeds=(1, 2), **SMALL)
    pd.testing.assert_frame_equal(a, b)


def test_bad_data_is_left_out_of_the_list_and_the_learning():
    M, ends = _table()
    day = ends[-1]
    M.loc[(M["date"] == day) & (M["symbol"] == "S3"), "clean"] = False
    out, info = learned.rank_day(M, day, seeds=(1,), **SMALL)
    assert "S3" not in set(out["symbol"]) and info["left_out_bad_data"] == ["S3"]
    assert learned.split_size_jumps(pd.Series([100, 98, 19.6, 20, 200, 190])).tolist() == \
        [False, False, True, False, True, False]


def test_too_little_history_is_an_error():
    M, ends = _table(months=12)
    with pytest.raises(RuntimeError, match="months of history"):
        learned.rank_day(M, ends[-1], seeds=(1,), **SMALL)


def test_outcomes_use_next_opens_and_skip_missed_splits():
    cal = pd.bdate_range("2026-01-01", "2026-03-10")
    ends = list(pd.Series(cal, index=cal).groupby(cal.to_period("M")).max())
    O = pd.DataFrame({"A": np.linspace(100, 150, len(cal)), "B": 100.0, "C": 100.0}, index=cal)
    J = pd.DataFrame(0, index=cal, columns=list("ABC"))
    J.loc["2026-02-10":, "C"] = 1                    # C jumps inside February
    M = pd.DataFrame([{"symbol": s, "date": d, "clean": True} for d in ends for s in "ABC"])
    out = learned.add_outcomes(M, O, J, ends).set_index(["date", "symbol"])
    a, b = cal[cal > ends[0]][0], cal[cal > ends[1]][0]
    want = O.loc[b, "A"] / O.loc[a, "A"] - 1
    assert out.loc[(ends[0], "A"), "fwd"] == pytest.approx(want)
    assert out.loc[(ends[0], "A"), "y"] == pytest.approx(want / 2)          # minus the average of A and B
    assert out.loc[(ends[0], "A"), "known"] == b
    assert np.isnan(out.loc[(ends[0], "C"), "fwd"])
    assert out.loc[ends[-1], "fwd"].isna().all()


def _ranked(syms):
    return pd.DataFrame({"rank": range(1, len(syms) + 1), "symbol": syms, "score_pct": 1.0, "close": 100.0,
                         "mom_pct": 5.0, "above_200": True})


def test_saved_lists_are_never_rewritten(settings):
    learned.save_list(settings, "2026-12-31", _ranked(["A", "B"]), {"train_months": 100})
    with pytest.raises(FileExistsError):
        learned.save_list(settings, "2026-12-31", _ranked(["C"]), {})
    d = learned.load_list(settings, "2026-12-31")
    assert d["ranked"]["symbol"].tolist() == ["A", "B"] and d["version"] == learned.VERSION
    assert learned.load_list(settings, "2027-01-29") is None


def test_due_only_after_the_start_and_only_once(settings):
    dates = pd.bdate_range("2026-10-01", "2026-12-30")
    assert learned.due(settings, dates) == []                                # not started
    paper.start(settings, "2026-12-29", name=learned.NAME)
    assert paper.load(settings) is None                                      # momentum's own start is separate
    assert learned.due(settings, dates) == []                                # December isn't over
    full = dates.append(pd.DatetimeIndex(["2026-12-31"]))
    assert learned.due(settings, full) == [pd.Timestamp("2026-12-31")]
    learned.save_list(settings, "2026-12-31", _ranked(["A"]), {})
    assert learned.due(settings, full) == []


def test_paper_portfolio_follows_saved_lists_and_holds_when_one_is_missing(settings):
    cal = pd.bdate_range("2026-12-01", "2027-03-12")
    C = pd.DataFrame({s: 100.0 * np.cumprod(np.full(len(cal), 1 + g)) for s, g in
                      {"A": 0.003, "B": 0.001, "C": -0.001}.items()}, index=cal)
    E = pd.DataFrame(True, index=cal, columns=C.columns)
    panel = strategy.Panel(C, C, C, C, C, E, C)
    ends = strategy.month_ends(cal)[:3]                                      # Dec, Jan, Feb
    learned.save_list(settings, ends[0], _ranked(["A", "C"]), {})
    learned.save_list(settings, ends[2], _ranked(["B", "A"]), {})
    r = learned.simulate(settings, panel, None, ends[0])
    assert [e["signal_day"] for e in r["log"]] == [ends[0], ends[2]]         # January's list is missing: hold
    assert r["log"][0]["trade_day"] == cal[cal > ends[0]][0] and r["log"][0]["buy"] == ["A", "C"]
    assert r["log"][1]["keep"] == ["A"] and r["log"][1]["sell"] == ["C"] and r["log"][1]["buy"] == ["B"]


def test_update_makes_the_list_once_and_the_daily_run_reports_it(settings, tmp_path, monkeypatch):
    from nse_research.demo import build_demo
    db = settings.path("db_path")
    build_demo(db).close()
    st = Store(db)
    dates = pd.to_datetime(st.q("SELECT DISTINCT date FROM prices ORDER BY date")["date"])
    end = strategy.month_ends(pd.DatetimeIndex(dates))[-1]
    assert learned.update(settings, st) == ("paper trading not started (Learned list page)", [])
    paper.start(settings, end, name=learned.NAME)
    seen = []

    def fake_rank(M, day):
        seen.append(day)
        return _ranked(["AAA", "BBB"]), {"train_months": 99, "left_out_bad_data": []}
    monkeypatch.setattr(learned, "dataset", lambda *a, **k: None)
    monkeypatch.setattr(learned, "rank_day", fake_rank)
    s = type(settings)({**settings, "daily": {**settings["daily"], "report_dir": str(tmp_path / "rep")}})
    run = daily.run_daily(s, st, now=dates.iloc[-1].to_pydatetime().replace(hour=20), fetch=False, send=False)
    step = next(x for x in run.steps if x.name == "learned monthly list")
    assert step.status == "ok" and "AAA, BBB" in step.message and seen == [end]
    assert any(a["kind"] == "learned_list" for a in run.alerts_new)
    assert "Learned monthly list" in run.report_path.read_text()
    msg, made = learned.update(settings, st)
    assert made == [] and "nothing due" in msg and seen == [end]
    st.close()


def test_dataset_reads_nothing_after_the_day(settings):
    from nse_research.demo import build_demo
    db = settings.path("db_path")
    build_demo(db).close()
    st = Store(db)
    dates = pd.to_datetime(st.q("SELECT DISTINCT date FROM prices ORDER BY date")["date"])
    end = strategy.month_ends(pd.DatetimeIndex(dates))[-3]
    a = learned.dataset(st, settings, end)
    assert len(a) and a["date"].max() == end
    st.con.execute("UPDATE prices SET open = open * 3, close = close * 3, high = high * 3 WHERE date > ?",
                   [end.date()])
    b = learned.dataset(st, settings, end)
    pd.testing.assert_frame_equal(a, b)
    st.close()
