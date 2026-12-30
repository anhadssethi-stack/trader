"""Store, adjustment and fallback behaviour of the data layer."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from nse_research.data.adjust import apply_adjustments, detect_corp_actions
from nse_research.data.http import FetchError, NotFound
from nse_research.data.pipeline import Pipeline, latest_expected_day
from nse_research.data.sources.base import PRICE_COLS, finish
from nse_research.data.sources.yahoo import unadjust_splits
from nse_research.data.store import Store


def px_rows(day, symbols=("AAA", "BBB"), close=100.0, prev=None, source="nse_udiff"):
    return finish(pd.DataFrame([{
        "date": day, "symbol": s, "series": "EQ", "isin": None, "open": close, "high": close,
        "low": close, "close": close, "prev_close": prev if prev is not None else close,
        "volume": 1000, "turnover": 1000 * close, "trades": 10, "source": source} for s in symbols]),
        PRICE_COLS)


# ------------------------------------------------------------------ store
def test_upsert_is_idempotent_and_keep_existing_protects_nse_rows(tmp_path):
    st = Store(tmp_path / "a.duckdb")
    st.upsert_prices(px_rows(date(2026, 1, 5)))
    st.upsert_prices(px_rows(date(2026, 1, 5)))
    assert len(st.raw_prices()) == 2
    st.upsert_prices(px_rows(date(2026, 1, 5), close=999, source="yahoo"), keep_existing=True)
    assert set(st.raw_prices()["source"]) == {"nse_udiff"}
    st.upsert_prices(px_rows(date(2026, 1, 5), close=101))  # NSE re-fetch replaces
    assert st.raw_prices()["close"].iloc[0] == 101


def test_corp_action_dedupe_prefers_nse(tmp_path):
    st = Store(tmp_path / "a.duckdb")
    st.upsert_corp_actions(pd.DataFrame([{"symbol": "AAA", "ex_date": date(2026, 1, 7), "factor": 0.5,
                                          "source": "yahoo"}]))
    st.upsert_corp_actions(pd.DataFrame([{"symbol": "AAA", "ex_date": date(2026, 1, 6), "factor": 0.5,
                                          "source": "nse_prevclose"}]))
    ca = st.corp_actions()
    assert len(ca) == 1 and ca.iloc[0]["source"] == "nse_prevclose"


# ------------------------------------------------------------------ adjustments
def test_detect_and_apply_split():
    days = pd.bdate_range("2026-01-05", periods=4).date
    raw = pd.concat([
        px_rows(days[0], ["AAA"], 200, 198), px_rows(days[1], ["AAA"], 202, 200),
        px_rows(days[2], ["AAA"], 102, 101),  # 1:2 split, NSE prev close = 202/2
        px_rows(days[3], ["AAA"], 104, 102),
    ])
    ca = detect_corp_actions(raw, 0.02)
    assert len(ca) == 1 and ca.iloc[0]["factor"] == pytest.approx(0.5)
    adj = apply_adjustments(raw, ca)
    assert list(adj["close"]) == pytest.approx([100, 101, 102, 104])
    assert list(adj["volume"]) == pytest.approx([2000, 2000, 1000, 1000])


def test_detect_ignores_gaps_in_our_data():
    days = pd.bdate_range("2026-01-05", periods=3).date
    raw = pd.concat([px_rows(days[0], ["AAA"], 200), px_rows(days[2], ["AAA"], 150, prev=160)])
    market_days = list(days)  # day 1 exists in the market but is missing for AAA
    assert detect_corp_actions(raw, 0.02, market_days).empty


def test_yahoo_unadjust_restores_raw_prices():
    idx = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
    yahoo = pd.DataFrame({"Open": [100, 101, 102.0], "High": [100, 101, 102.0], "Low": [100, 101, 102.0],
                          "Close": [100, 101, 102.0], "Volume": [2000, 2000, 1000.0],
                          "Stock Splits": [0, 0, 2.0]}, index=idx)
    raw, acts = unadjust_splits(yahoo)
    assert list(raw["Close"]) == [200, 202, 102]
    assert list(raw["Volume"]) == [1000, 1000, 1000]
    assert acts == [(date(2026, 1, 7), 0.5)]


# ------------------------------------------------------------------ fallback
class FakeSrc:
    def __init__(self, behaviour, name):
        self.behaviour, self.name = behaviour, name
        self.calls = 0

    def supports(self, d):
        return True

    def fetch_day(self, d):
        self.calls += 1
        if self.behaviour == "notfound":
            raise NotFound("x")
        if self.behaviour == "blocked":
            raise FetchError("HTTP 403")
        if self.behaviour == "broken":
            raise KeyError("TckrSymb")  # e.g. NSE changed the file format
        return px_rows(d, source=self.name)

    fetch_delivery = None


class FakeYahoo:
    def __init__(self):
        self.calls = 0

    def fetch_range(self, symbols, start, end):
        self.calls += 1
        days = pd.bdate_range(start, end).date
        return pd.concat([px_rows(d, symbols, source="yahoo") for d in days]), \
            pd.DataFrame(columns=["symbol", "ex_date", "factor", "source"])

    def fetch_index(self, *a):
        return finish(pd.DataFrame(), ["date", "index_name", "open", "high", "low", "close", "source"])


class FakeLists:
    def index_constituents(self, index):
        return pd.DataFrame({"symbol": ["AAA", "BBB"], "company": ["A", "B"], "industry": ["X", "Y"],
                             "series": ["EQ", "EQ"], "isin": [None, None]})

    def fno_symbols(self):
        return pd.DataFrame({"symbol": ["AAA"]})


def _pipe(settings, primary, secondary):
    st = Store(settings.path("db_path"))
    srcs = {"nse_udiff": primary, "nse_legacy": FakeSrc("notfound", "nse_legacy"),
            "nse_full_bhav": secondary, "nse_mto": None, "nse_index_close": FakeSrc("notfound", "ix"),
            "yahoo": FakeYahoo(), "lists": FakeLists()}
    return Pipeline(settings, st, http=object(), sources=srcs), st


def test_falls_back_to_next_nse_source_when_primary_is_broken(settings):
    pipe, st = _pipe(settings, FakeSrc("broken", "nse_udiff"), FakeSrc("ok", "nse_full_bhav"))
    rep = pipe.update(date(2026, 1, 5), date(2026, 1, 9))
    assert set(rep.prices.values()) == {"nse_full_bhav"}
    assert set(st.raw_prices()["source"]) == {"nse_full_bhav"}
    errs = st.q("SELECT * FROM fetch_log WHERE status='error'")
    assert len(errs) == 5 and "KeyError" in errs["message"].iloc[0]


def test_falls_back_to_yahoo_when_nse_blocked(settings):
    pipe, st = _pipe(settings, FakeSrc("blocked", "nse_udiff"), FakeSrc("blocked", "nse_full_bhav"))
    rep = pipe.update(date(2026, 1, 5), date(2026, 1, 9))
    assert set(rep.prices.values()) == {"yahoo"}
    assert pipe.src["yahoo"].calls == 1  # one batched call for all missing days
    assert len(st.raw_prices()) == 10


def test_days_with_no_file_anywhere_become_holidays_and_are_not_retried(settings):
    pipe, st = _pipe(settings, FakeSrc("notfound", "nse_udiff"), FakeSrc("notfound", "nse_full_bhav"))
    pipe.src["yahoo"].fetch_range = lambda *a: (finish(pd.DataFrame(), PRICE_COLS),
                                               pd.DataFrame(columns=["symbol", "ex_date", "factor", "source"]))
    rep = pipe.update(date(2026, 1, 5), date(2026, 1, 6))
    assert set(rep.prices.values()) == {"holiday"}
    rep2 = pipe.update(date(2026, 1, 5), date(2026, 1, 6))
    assert rep2.days_requested == 0


def test_already_stored_days_are_not_refetched(settings):
    primary = FakeSrc("ok", "nse_udiff")
    pipe, st = _pipe(settings, primary, FakeSrc("ok", "nse_full_bhav"))
    pipe.update(date(2026, 1, 5), date(2026, 1, 9))
    calls = primary.calls
    pipe.update(date(2026, 1, 5), date(2026, 1, 9))
    assert primary.calls == calls


def test_latest_expected_day_respects_publish_time_and_weekends():
    from datetime import datetime

    from nse_research.data.pipeline import IST
    assert latest_expected_day(19, datetime(2026, 11, 27, 18, 0, tzinfo=IST)) == date(2026, 11, 26)
    assert latest_expected_day(19, datetime(2026, 11, 27, 20, 0, tzinfo=IST)) == date(2026, 11, 27)
    assert latest_expected_day(19, datetime(2026, 11, 29, 20, 0, tzinfo=IST)) == date(2026, 11, 27)


def test_yahoo_filled_days_are_upgraded_to_nse_when_it_comes_back(settings):
    primary = FakeSrc("blocked", "nse_udiff")
    pipe, st = _pipe(settings, primary, FakeSrc("blocked", "nse_full_bhav"))
    pipe.update(date(2026, 1, 5), date(2026, 1, 9))
    assert set(st.raw_prices()["source"]) == {"yahoo"}
    pipe.src["nse_udiff"] = FakeSrc("ok", "nse_udiff")
    pipe.update(date(2026, 1, 5), date(2026, 1, 9))
    assert set(st.raw_prices()["source"]) == {"nse_udiff"}


class StaleFileSrc(FakeSrc):
    """Mimics NSE serving the previous trading day's file under a holiday's date."""

    def fetch_day(self, d):
        self.calls += 1
        return px_rows(pd.Timestamp(d) - pd.tseries.offsets.BDay(1), source=self.name)


def test_file_for_a_different_day_is_not_stored_and_day_becomes_holiday(settings):
    pipe, st = _pipe(settings, FakeSrc("notfound", "nse_udiff"), StaleFileSrc("ok", "nse_full_bhav"))
    pipe.src["yahoo"].fetch_range = lambda *a: (finish(pd.DataFrame(), PRICE_COLS),
                                               pd.DataFrame(columns=["symbol", "ex_date", "factor", "source"]))
    rep = pipe.update(date(2026, 11, 24), date(2026, 11, 24))
    assert rep.prices[date(2026, 11, 24)] == "holiday"
    assert st.raw_prices().empty
    msg = st.q("SELECT message FROM fetch_log WHERE source='nse_full_bhav'")["message"].iloc[0]
    assert "2026-11-23" in msg


def test_index_days_from_yahoo_are_upgraded_to_nse(settings):
    pipe, st = _pipe(settings, FakeSrc("ok", "nse_udiff"), FakeSrc("ok", "nse_full_bhav"))
    st.upsert_index(pd.DataFrame({"date": [date(2026, 1, 5)], "index_name": ["Nifty 500"], "open": [1.0],
                                  "high": [1.0], "low": [1.0], "close": [1.0], "source": ["yahoo"]}))

    class Ix:
        calls = 0

        def fetch_day(self, d):
            Ix.calls += 1
            return pd.DataFrame({"date": [d], "index_name": ["Nifty 500"], "open": [2.0], "high": [2.0],
                                 "low": [2.0], "close": [2.0], "source": ["nse_index_close"]})
    pipe.src["nse_index_close"] = Ix()
    pipe.update(date(2026, 1, 5), date(2026, 1, 5))
    assert st.index_prices("Nifty 500")["source"].tolist() == ["nse_index_close"]


def test_suspicious_moves_flags_unadjusted_split(tmp_path):
    from nse_research.data.quality import suspicious_moves
    st = Store(tmp_path / "q.duckdb")
    st.upsert_prices(px_rows(date(2026, 1, 5), close=100))
    st.upsert_prices(px_rows(date(2026, 1, 6), close=101))
    st.upsert_prices(px_rows(date(2026, 1, 7), close=50))   # 1:2 split nobody adjusted
    bad = suspicious_moves(st, ["EQ"])
    assert len(bad) == bad["symbol"].nunique() >= 1 and (bad["move_pct"] < -40).all()


# ------------------------------------------------------------------ splits NSE didn't flag
def test_infer_gap_actions_rules():
    from nse_research.data.adjust import infer_gap_actions
    rows = pd.DataFrame([
        # 1:10 split, NSE prev_close not adjusted -> inferred
        {"symbol": "A", "date": date(2020, 1, 6), "open": 41.0, "prev_close": 410.0, "last_close": 410.0},
        # NSE already adjusted prev_close -> handled by detect_corp_actions, skip here
        {"symbol": "B", "date": date(2020, 1, 6), "open": 205.0, "prev_close": 205.0, "last_close": 410.0},
        # ordinary 15% fall -> not an action
        {"symbol": "C", "date": date(2020, 1, 6), "open": 85.0, "prev_close": 100.0, "last_close": 100.0},
        # already known action two days earlier -> skip
        {"symbol": "D", "date": date(2020, 1, 8), "open": 50.0, "prev_close": 100.0, "last_close": 100.0},
        # 1:5 consolidation (price jumps 5x), no prev_close (Yahoo row) -> inferred
        {"symbol": "E", "date": date(2020, 1, 6), "open": 500.0, "prev_close": np.nan, "last_close": 100.0},
    ])
    known = pd.DataFrame({"symbol": ["D"], "ex_date": [date(2020, 1, 6)], "factor": [0.5], "source": ["yahoo"]})
    out = infer_gap_actions(rows, known).set_index("symbol")
    assert set(out.index) == {"A", "E"}
    assert out.loc["A", "factor"] == pytest.approx(0.1) and out.loc["E", "factor"] == pytest.approx(5.0)


def test_pipeline_repairs_unflagged_split(settings):
    st = Store(settings.path("db_path"))
    pipe = Pipeline(settings, st, http=object(), sources={})
    st.upsert_prices(px_rows(date(2026, 1, 5), symbols=("AAA",), close=400))
    st.upsert_prices(px_rows(date(2026, 1, 6), symbols=("AAA",), close=404))
    st.upsert_prices(px_rows(date(2026, 1, 7), symbols=("AAA",), close=101, prev=404))  # 1:4, unflagged
    found = pipe.infer_gap_actions(date(1990, 1, 1))
    assert len(found) == 1 and found["factor"].iloc[0] == pytest.approx(0.25, rel=0.01)
    adj = st.adjusted_prices(["AAA"])
    assert adj["close"].tolist() == pytest.approx([100, 101, 101], rel=0.01)
    assert len(pipe.infer_gap_actions(date(1990, 1, 1))) == 0     # running it again adds nothing


def test_fund_units_are_recognised(tmp_path):
    st = Store(tmp_path / "f.duckdb")
    rows = px_rows(date(2026, 1, 5), symbols=("GOLDBEES", "RELIANCE"))
    rows.loc[rows["symbol"] == "GOLDBEES", "isin"] = "INF204KB17I5"
    rows.loc[rows["symbol"] == "RELIANCE", "isin"] = "INE002A01018"
    st.upsert_prices(rows)
    assert st.fund_symbols() == {"GOLDBEES"}


# ------------------------------------------------------------------ NSE's corporate-action file
BC = b"""SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE
BE,BOSCHLTD,Bosch Limited,2026-12-23,,,2026-12-23,,,BONUS 3:1
EQ,BOSCHLTD,Bosch Limited,2026-12-23,,,2026-12-23,,,BONUS 3:1
EQ,BOSCHLTD,Bosch Limited,2026-12-23,,,2026-12-23,,,FVSPLT FRM RS 10 TO RS 2
EQ,DIVCO,Dividend Co,2026-12-23,,,2026-12-23,,,DIV - RS 115 PER SH
EQ,OLDCO,Old Co, ,14/07/2021,05/08/2021,12/07/2021, , ,BONUS 1:1
N0,105ASPL28,ASPL 10.5% 2028,2026-12-22,,,2026-12-22,,,INTEREST PAYMENT
"""


@pytest.mark.parametrize("text, factor", [
    ("BONUS 3:1", 1 / 4), ("BONUS 1:2", 2 / 3), ("BONUS 17:25", 25 / 42), ("FVSPLT FRM RS 10 TO RE 1", 0.1),
    ("FV SPLT FRM RS10 TO RS 2", 0.2), ("FVSPLT FRMRS 100 TO RE 1", 0.01), ("FV SPLT FRM RS 10 TO 1", 0.1),
    ("BON1:1/FVSPLTFRMRS5TORS2", 0.2), ("SCH AGMT-BONUS NCRPS 4:1", None), ("SCH AGMT-BONUS NCRPS46:1", None),
    ("RIGHTS 4:5 @PRM RS 1.56", None), ("DIV - RS 4/SPLDIV - RS 8", None), ("DEMERGER", None), ("", None)])
def test_purpose_factor(text, factor):
    from nse_research.data.adjust import purpose_factor
    assert purpose_factor(text) == (None if factor is None else pytest.approx(factor))


def test_corp_file_combines_split_and_bonus():
    from nse_research.data.sources.nse import NseCorpActionFile
    df = NseCorpActionFile.parse(BC).set_index("symbol")
    assert set(df.index) == {"BOSCHLTD", "OLDCO"}
    assert df.at["BOSCHLTD", "factor"] == pytest.approx(1 / 20) and df.at["BOSCHLTD", "ex_date"] == date(2026, 12, 23)
    assert df.at["OLDCO", "ex_date"] == date(2021, 7, 12)


class FakeCorp:
    name = "nse_corp_file"

    def __init__(self, files):
        self.files, self.calls = files, []

    def fetch_day(self, d):
        self.calls.append(d)
        f = self.files.get(d)
        if f is None:
            raise NotFound("x")
        if isinstance(f, Exception):
            raise f
        return pd.DataFrame(f, columns=["symbol", "ex_date", "factor", "source", "purpose"])


def _corp_pipe(settings, tmp_path, files, days):
    st = Store(tmp_path / "c.duckdb")
    prev = days[0][1]
    for d, close in days:
        st.upsert_prices(px_rows(d, ["AAA"], close, prev))        # raw previous close: NSE flags nothing
        prev = close
    src = FakeCorp(files)
    return Pipeline(settings, st, http=object(), sources={"nse_corp_file": src}), st, src


def test_official_terms_replace_the_gap_estimate(settings, tmp_path):
    d1, d2 = date(2026, 12, 22), date(2026, 12, 23)
    act = ("AAA", d2, 0.05, "nse_corp_file", "BONUS 3:1 + SPLIT")
    pipe, st, src = _corp_pipe(settings, tmp_path, {d1: [act]}, [(d1, 54735.0), (d2, 3500.0)])
    pipe.refresh_corp_actions(d1)
    assert st.corp_actions()["source"].tolist() == ["gap_inferred"]    # off by the day's own move (0.0639)
    assert len(pipe.official_corp_actions()) == 1                      # d2's own file is missing: d1's lists it
    ca = st.corp_actions()
    assert ca["source"].tolist() == ["nse_corp_file"] and ca["factor"].iloc[0] == 0.05
    pipe.refresh_corp_actions(d1)
    assert st.corp_actions()["factor"].tolist() == [0.05] and pipe.official_corp_actions().empty


def test_small_bonus_is_found_and_postponed_split_ignored(settings, tmp_path):
    d1, d2, d3 = date(2026, 12, 21), date(2026, 12, 22), date(2026, 12, 23)
    pipe, st, _ = _corp_pipe(settings, tmp_path, {
        d2: [("AAA", d2, 0.5, "nse_corp_file", "BONUS 1:1")], d3: [("AAA", d3, 2 / 3, "nse_corp_file", "BONUS 1:2")]},
        [(d1, 300.0), (d2, 303.0), (d3, 200.0)])
    assert pipe.official_corp_actions()["ex_date"].tolist() == [d3]
    assert list(st.adjusted_prices(["AAA"])["close"]) == pytest.approx([200, 202, 200])


def test_corp_files_stop_after_two_failures_and_never_raise(settings, tmp_path):
    days = [date(2026, 12, d) for d in (21, 22, 23, 24)]
    pipe, _, src = _corp_pipe(settings, tmp_path, {d: FetchError("no DNS") for d in days}, [(d, 100.0) for d in days])
    assert pipe.official_corp_actions().empty and len(src.calls) == 2


def test_consolidation_after_a_trading_halt_uses_nse_prev_close(settings, tmp_path):
    # CCAVENUE, 10:1: last traded 12 Oct at 13.83, back on 19 Oct with a new ISIN and previous close 138.30
    d1, mid, d2 = date(2026, 10, 12), date(2026, 10, 14), date(2026, 10, 19)
    st = Store(tmp_path / "h.duckdb")
    st.upsert_prices(px_rows(d1, ["CC", "GAP"], 13.83).assign(isin="INE483S01020"))
    st.upsert_prices(px_rows(mid, ["ZZZ"], 50))
    st.upsert_prices(px_rows(d2, ["CC"], 135.65, 138.30).assign(isin="INE483S01038"))
    st.upsert_prices(px_rows(d2, ["GAP"], 135.65, 138.30).assign(isin="INE483S01020"))   # same ISIN: our data gap
    Pipeline(settings, st, http=object(), sources={}).refresh_corp_actions(d1)
    ca = st.corp_actions()
    assert ca["symbol"].tolist() == ["CC"] and ca["factor"].iloc[0] == pytest.approx(10.0)
    assert ca["source"].iloc[0] == "nse_prevclose"
