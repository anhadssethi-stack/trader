"""The learned monthly list (research round 6): a model that learns from past months which stocks did best next.

PAPER ONLY. In testing it did about as well as the plain 12-1 momentum list with smaller falls, but not by
enough to rule out luck, so it is followed forward on paper next to momentum.

How it works (fixed before the forward test; changing any of it means starting the paper test again):
- Pool: at each month-end, the stocks in the top `backtest.top_n` by 20-day turnover that day that pass the
  backtest's price, turnover and ATR filters. Unlike momentum there is no 200 DMA filter: the model sees the trend.
- Inputs: 34 price, volume and delivery measures known at that close (`features`).
- What it learns: each stock's return over the next month (next open to the open after the following month-end),
  minus that month's average for the pool, limited to ±30%.
- When it learns: at the start of each quarter, only from months whose outcome was already known by then.
- Score: the average of 5 boosted-tree models that differ only in their random seed. Hold the top 10, bought at
  the next open, equal slots, until they drop off the next month-end's list. No stop.
- Bad data guard: a stock with an unexplained one-day jump of a split's size in the last year (NSE's files missed
  the split, bonus or consolidation) is left out, both for learning and for picking.

Each month-end's list is written once to data/learned_lists/ by the daily run and never changed. The paper
portfolio only ever reads those files, so later data or code changes can't rewrite its record.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import paper, strategy

log = logging.getLogger(__name__)

NAME = "learned"                 # data/learned_paper.yaml
VERSION = 1                      # written into each list; raise it if the recipe below ever changes
SEEDS = (1, 2, 3, 4, 5)
TARGET_CLIP = 0.30
JUMP_LOW, JUMP_HIGH = 0.62, 1.60  # one-day close ratio outside this = a missed split / bonus / consolidation
JUMP_DAYS = 252
MIN_TRAIN_MONTHS = 24

# What research round 6 found (data to 21 Dec 2026), shown on the page. Results, not settings.
RESEARCH = {"oos_period": "Nov 2023 to Dec 2026", "ret_low": 29, "ret_high": 36, "dd_low": 18, "dd_high": 20,
            "mom_ret": 34, "mom_dd": 31, "dd_all_low": 34, "dd_all_high": 37, "mom_dd_all": 45,
            "edge": 2.9, "edge_low": -11, "edge_high": 17}


# ------------------------------------------------------------------ inputs
def features(d: pd.DataFrame) -> pd.DataFrame:
    """Inputs for every day of one stock. d: output of indicators.add_indicators. Uses bars up to that day only."""
    c, h, lo, o, v = (d[k].astype(float) for k in ("close", "high", "low", "open", "volume"))
    a = d["atr"]
    r = c.pct_change(fill_method=None)
    f = {f"ret{n}": c / c.shift(n) - 1 for n in (1, 5, 21, 63, 126, 252)}
    f["mom12_1"] = c.shift(21) / c.shift(252) - 1
    f["mom6_1"] = c.shift(21) / c.shift(126) - 1
    f["rs63"], f["rs126"] = d["rs63"], d["rs126"]
    for n in (20, 50, 200):
        f[f"dist{n}"] = (c - d[f"dma{n}"]) / a
    f["slope50"] = d["dma50"] / d["dma50"].shift(21) - 1
    f["slope200"] = d["dma200"] / d["dma200"].shift(21) - 1
    f["rsi"], f["macd_h"], f["atr_pct"] = d["rsi"], d["macd_hist"] / a, d["atr_pct"]
    f["atr_chg"] = a / a.shift(63) - 1
    f["vol63"] = r.rolling(63, min_periods=50).std()
    f["skew63"] = r.rolling(63, min_periods=50).skew()
    f["maxret21"] = r.rolling(21, min_periods=15).max()
    f["vol_ratio"] = np.log(d["vol_ratio"].clip(0.05, 50))
    f["vol_trend"] = np.log((d["vol_avg"] / v.shift(1).rolling(120, min_periods=60).mean()).clip(0.05, 20))
    f["turnover"] = np.log(d["turnover_avg_cr"].clip(lower=0.01))
    f["hi52"] = c / h.rolling(252, min_periods=200).max() - 1
    f["lo52"] = c / lo.rolling(252, min_periods=200).min() - 1
    f["clv"] = (c - lo) / (h - lo).replace(0, np.nan)
    f["gap"] = (o - c.shift(1)) / a
    f["day_atr"] = (c - c.shift(1)) / a
    f["bo20"], f["bo55"] = (c - d["high20"]) / a, (c - d["high55"]) / a
    if "deliv_pct" in d:
        f["deliv"], f["deliv_rel"] = d["deliv_pct"], d["deliv_pct"] / d["deliv_avg"]
    else:
        f["deliv"] = f["deliv_rel"] = np.nan
    return pd.DataFrame(f, index=d.index).replace([np.inf, -np.inf], np.nan)


def split_size_jumps(close: pd.Series) -> pd.Series:
    """True on days whose split-adjusted close moved by a split's size: almost always a missed corporate action."""
    r = close.astype(float) / close.astype(float).shift(1)
    return (r < JUMP_LOW) | (r > JUMP_HIGH)


# ------------------------------------------------------------------ the learner
class Trees:
    """Gradient-boosted regression trees on binned inputs (squared error), in numpy so nothing needs installing.
    Missing inputs get their own bin."""
    BINS = 64

    def __init__(self, trees=300, depth=3, lr=0.03, lam=20.0, min_leaf=200, sub=0.5, col=0.5, seed=1):
        self.trees, self.depth, self.lr, self.lam = trees, depth, lr, lam
        self.min_leaf, self.sub, self.col, self.seed = min_leaf, sub, col, seed

    def _bin(self, X):
        out = np.zeros(X.shape, np.int64)
        for j in range(X.shape[1]):
            b = np.searchsorted(self.q[j], X[:, j], side="right") + 1
            b[np.isnan(X[:, j])] = 0
            out[:, j] = b
        return out

    def _go(self, B, feat, thr):
        node = np.zeros(len(B), np.int64)
        rows = np.arange(len(B))
        for d in range(self.depth):
            q = (1 << d) - 1 + node
            j = feat[q]
            node = 2 * node + ((j >= 0) & (B[rows, np.maximum(j, 0)] > thr[q]))
        return node

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        n, p = X.shape
        cuts = np.linspace(0, 1, self.BINS - 2)[1:-1]
        self.q = [np.unique(np.nanquantile(X[:, j], cuts)) if np.isfinite(X[:, j]).any() else np.array([0.0])
                  for j in range(p)]
        B = self._bin(X)
        rng = np.random.default_rng(self.seed)
        self.base = float(y.mean())
        r = y - self.base
        nb, ni, nl = self.BINS, (1 << self.depth) - 1, 1 << self.depth
        self.feat = np.full((self.trees, ni), -1, np.int64)
        self.thr = np.zeros((self.trees, ni), np.int64)
        self.leaf = np.zeros((self.trees, nl))
        for t in range(self.trees):
            rows = np.flatnonzero(rng.random(n) < self.sub)
            use = np.flatnonzero(rng.random(p) < self.col)
            if len(rows) and len(use):
                k = len(use)
                S = (B[np.ix_(rows, use)] + np.arange(k) * nb).ravel()     # one histogram slot per input and bin
                w = np.repeat(r[rows], k)
                node = np.zeros(len(rows), np.int64)
                for d in range(self.depth):
                    W, off = 1 << d, (1 << d) - 1
                    idx = S + np.repeat(node, k) * (k * nb)
                    H = np.bincount(idx, w, W * k * nb).reshape(W, k, nb)
                    C = np.bincount(idx, minlength=W * k * nb).reshape(W, k, nb)
                    G, N = H.sum(2, keepdims=True), C.sum(2, keepdims=True)
                    g, c = H.cumsum(2)[:, :, :-1], C.cumsum(2)[:, :, :-1]
                    gain = g * g / (c + self.lam) + (G - g) ** 2 / (N - c + self.lam) - G * G / (N + self.lam)
                    gain[(c < self.min_leaf) | (N - c < self.min_leaf)] = -np.inf
                    flat = gain.reshape(W, -1)
                    best = flat.argmax(1)
                    ok = flat[np.arange(W), best] > 1e-9
                    self.feat[t, off:off + W] = np.where(ok, use[best // (nb - 1)], -1)
                    self.thr[t, off:off + W] = np.where(ok, best % (nb - 1), 0)
                    j, th = self.feat[t, off + node], self.thr[t, off + node]
                    node = 2 * node + ((j >= 0) & (B[rows, np.maximum(j, 0)] > th))
                self.leaf[t] = (self.lr * np.bincount(node, r[rows], nl)
                                / (np.bincount(node, minlength=nl) + self.lam))
            r = r - self.leaf[t][self._go(B, self.feat[t], self.thr[t])]
        return self

    def predict(self, X):
        B = self._bin(np.asarray(X, float))
        out = np.full(len(B), self.base)
        for t in range(self.trees):
            out += self.leaf[t][self._go(B, self.feat[t], self.thr[t])]
        return out


# ------------------------------------------------------------------ the monthly table
def month_rows(sym: str, px: pd.DataFrame, settings, bench, top_days: set, ends: np.ndarray):
    """(one row of inputs per month-end the stock was in the pool, its opens and running count of jumps)."""
    from ..backtest.engine import _eligible
    from ..indicators.core import add_indicators
    cfg = settings["scanner"]
    d = add_indicators(px.sort_values("date").reset_index(drop=True), cfg, bench)
    dates = pd.to_datetime(d["date"])
    jump = split_size_jumps(d["close"])
    clean = jump.astype(int).rolling(JUMP_DAYS, min_periods=1).sum() == 0
    m = (dates.isin(ends) & _eligible(d, settings["backtest"], cfg, top_days)).to_numpy()
    rows = features(d)[m]
    rows.insert(0, "symbol", sym)
    rows.insert(1, "date", dates[m])
    rows.insert(2, "close", d["close"][m].astype(float))
    rows.insert(3, "clean", clean[m])
    side = pd.DataFrame({"symbol": sym, "date": dates, "open": d["open"].astype(float), "jumps": jump.cumsum()})
    return rows, side


def add_outcomes(M: pd.DataFrame, O: pd.DataFrame, J: pd.DataFrame, ends) -> pd.DataFrame:
    """Adds `y` (next month's return minus the pool's average) and `known` (the day that outcome was certain).
    O, J: opens and running jump counts, dates × symbols. Rows with no outcome yet get NaN / NaT."""
    cal, ends = O.index, [pd.Timestamp(e) for e in ends]
    O, J = O.ffill(), J.ffill()
    M = M.reset_index(drop=True)
    fwd, known = np.full(len(M), np.nan), np.full(len(M), np.datetime64("NaT", "ns"))
    for a, b in zip(ends[:-1], ends[1:]):
        i, k = cal.searchsorted(a, "right"), cal.searchsorted(b, "right")
        g = M.index[(M["date"] == a) & M["clean"]]
        if k >= len(cal) or not len(g):              # the open after `b` hasn't happened yet
            continue
        s = M.loc[g, "symbol"]
        r = O.iloc[k][s].to_numpy() / O.iloc[i][s].to_numpy() - 1
        r[J.iloc[k][s].to_numpy() != J.iloc[i][s].to_numpy()] = np.nan      # a missed split in the holding month
        fwd[g] = r
        known[g] = np.datetime64(cal[k], "ns")
    M["fwd"], M["known"] = fwd, known
    M["y"] = (M["fwd"] - M.groupby("date")["fwd"].transform("mean")).clip(-TARGET_CLIP, TARGET_CLIP)
    return M


def dataset(store, settings, day, batch: int = 100) -> pd.DataFrame:
    """Every month-end's pool up to and including `day`, with inputs and outcomes. Nothing after `day` is read."""
    from ..backtest.engine import backtest_symbols, top_turnover_days
    day = pd.Timestamp(day)
    top = top_turnover_days(store, settings)
    days = pd.DatetimeIndex(sorted(set().union(*top.values()))) if top else pd.DatetimeIndex([])
    days = days[days <= day]
    ends = [pd.Timestamp(x) for x in pd.Series(days, index=days).groupby(days.to_period("M")).max()]
    funds = set(store.fund_symbols())
    syms = [x for x in backtest_symbols(settings, store) if x in top and x not in funds]
    b = store.index_prices(settings["benchmark"]["index_name"])
    bench = b[pd.to_datetime(b["date"]) <= day].set_index("date")["close"] if not b.empty else None
    parts, side = [], []
    for k in range(0, len(syms), batch):
        px = store.adjusted_prices(syms[k:k + batch], series=settings["universe"]["series"])
        px = px[pd.to_datetime(px["date"]) <= day]
        for sym, g in px.groupby("symbol"):
            if len(g) >= settings["scanner"]["min_history_days"]:
                rows, s = month_rows(sym, g, settings, bench, top[sym], np.array(ends, dtype="datetime64[ns]"))
                if len(rows):
                    parts.append(rows)
                    side.append(s)
    if not parts:
        return pd.DataFrame()
    S = pd.concat(side, ignore_index=True)
    O = S.pivot(index="date", columns="symbol", values="open")
    J = S.pivot(index="date", columns="symbol", values="jumps")
    return add_outcomes(pd.concat(parts, ignore_index=True), O, J, ends)


NOT_INPUTS = {"symbol", "date", "close", "clean", "fwd", "known", "y"}


def rank_day(M: pd.DataFrame, day, seeds=SEEDS, **tree_args) -> tuple[pd.DataFrame, dict]:
    """The pool on `day`, best score first, from models trained at the start of that quarter."""
    day = pd.Timestamp(day)
    cut = day.to_period("Q").start_time
    cols = [c for c in M.columns if c not in NOT_INPUTS]
    tr = M[(M["known"] < cut) & M["y"].notna()]
    now = M[M["date"] == day]
    left_out = sorted(now.loc[~now["clean"], "symbol"])
    now = now[now["clean"]]
    if tr["date"].nunique() < MIN_TRAIN_MONTHS:
        raise RuntimeError(f"only {tr['date'].nunique()} months of history to learn from (need {MIN_TRAIN_MONTHS})")
    if now.empty:
        raise RuntimeError(f"no eligible stocks on {day.date()}")
    X, y, Z = tr[cols].to_numpy(float), tr["y"].to_numpy(float), now[cols].to_numpy(float)
    score = np.mean([Trees(seed=k, **tree_args).fit(X, y).predict(Z) for k in seeds], axis=0)
    out = pd.DataFrame({"symbol": now["symbol"].to_numpy(), "score_pct": score * 100, "close": now["close"].to_numpy(),
                        "mom_pct": now["mom12_1"].to_numpy() * 100, "above_200": (now["dist200"] > 0).to_numpy()})
    out = out.sort_values(["score_pct", "symbol"], ascending=[False, True]).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    info = {"trained_before": str(cut.date()), "train_months": int(tr["date"].nunique()), "train_rows": int(len(tr)),
            "left_out_bad_data": left_out}
    return out, info


# ------------------------------------------------------------------ saved lists
def lists_dir(settings) -> Path:
    return paper.path(settings, NAME).parent / "learned_lists"


def load_list(settings, day) -> dict | None:
    p = lists_dir(settings) / f"{pd.Timestamp(day).date()}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    d["ranked"] = pd.DataFrame(d["ranked"])
    return d


def saved_days(settings) -> list[pd.Timestamp]:
    return sorted(pd.Timestamp(p.stem) for p in lists_dir(settings).glob("????-??-??.json"))


def save_list(settings, day, ranked: pd.DataFrame, info: dict) -> Path:
    """Writes the list once. An existing list is never replaced."""
    p = lists_dir(settings) / f"{pd.Timestamp(day).date()}.json"
    if p.exists():
        raise FileExistsError(f"{p.name} already exists; lists are never rewritten")
    p.parent.mkdir(parents=True, exist_ok=True)
    d = {"day": str(pd.Timestamp(day).date()), "made": datetime.now().isoformat(timespec="seconds"),
         "version": VERSION, **info, "ranked": json.loads(ranked.round(4).to_json(orient="records"))}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    tmp.replace(p)
    return p


def due(settings, dates) -> list[pd.Timestamp]:
    """Completed month-ends since paper trading started that have no saved list yet."""
    state = paper.load(settings, NAME)
    if not state:
        return []
    have = set(saved_days(settings))
    return [d for d in strategy.month_ends(pd.DatetimeIndex(dates))
            if d >= pd.Timestamp(state["start_after"]) and d not in have]


def update(settings, store) -> tuple[str, list[dict]]:
    """The daily-run step: make the list for any month-end that needs one. -> (message, lists made)."""
    if not paper.load(settings, NAME):
        return "paper trading not started (Learned list page)", []
    dates = pd.to_datetime(store.q("SELECT DISTINCT date FROM prices ORDER BY date")["date"])
    todo, made = due(settings, dates), []
    for day in todo:
        ranked, info = rank_day(dataset(store, settings, day), day)
        save_list(settings, day, ranked, info)
        made.append({"day": day, "top": list(ranked["symbol"][:strategy.params(settings)["top_n"]])})
    if not made:
        return f"nothing due; next list after the close on about {strategy.next_month_end(dates.iloc[-1]):%d %b %Y}", []
    return "; ".join(f"{m['day']:%d %b %Y} list: {', '.join(m['top'])}" for m in made), made


def ranker(settings):
    """For strategy.simulate: the saved list for a month-end, or None (keep the holdings) if there isn't one."""
    def f(_panel, day):
        d = load_list(settings, day)
        return None if d is None else d["ranked"]
    return f


def simulate(settings, panel, bench, start) -> dict:
    """The paper portfolio from the month-end `start`, using only saved lists."""
    pr = {**strategy.params(settings), "keep_while_rank": None}
    return strategy.simulate(panel, bench, pr, settings["costs"], start, ranker=ranker(settings))
