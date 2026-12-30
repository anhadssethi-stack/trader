"""Split / bonus adjustment.

NSE bhavcopies are raw: on a split's ex-date the price simply drops. Three ways to
know about it, best first:
1. NSE's daily corporate-action file gives the exact terms ("BONUS 3:1", "FVSPLT FRM
   RS 10 TO RS 2"): `purpose_factor` turns them into a factor.
2. Some bhavcopies carry an *adjusted* previous close on the ex-date (PREVCLOSE), so
   factor = prev_close(ex-date) / close(previous trading day). Others don't (BOSCHLTD,
   23 Dec 2026).
3. An overnight gap of more than 40% (`infer_gap_actions`), which is only an estimate:
   it includes the day's real price move.
Ordinary dividends are normally not adjusted by NSE and are ignored here, and so are
rights issues and demergers unless 2 or 3 picks them up.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def detect_corp_actions(raw: pd.DataFrame, min_change: float = 0.02,
                        market_days: list | None = None) -> pd.DataFrame:
    """Find ex-dates where NSE's prev_close differs from our stored last close.

    Only compares consecutive *market* days, so a gap in our own data can never be
    mistaken for a split. Returns [symbol, ex_date, factor, source].
    """
    cols = ["symbol", "ex_date", "factor", "source"]
    if raw.empty:
        return pd.DataFrame(columns=cols)
    df = raw.sort_values(["symbol", "date"]).copy()
    df["date"] = pd.to_datetime(df["date"])
    days = pd.DatetimeIndex(sorted(pd.to_datetime(market_days if market_days is not None
                                                  else df["date"].unique())))
    if len(days) < 2:
        return pd.DataFrame(columns=cols)
    prev_market = pd.Series(days[:-1], index=days[1:])
    g = df.groupby("symbol", sort=False)
    df["last_close"] = g["close"].shift(1)
    df["last_date"] = g["date"].shift(1)
    df["expected_prev"] = df["date"].map(prev_market)
    ok = (df["prev_close"].notna() & df["last_close"].notna()
          & (df["last_date"] == df["expected_prev"]) & (df["last_close"] > 0))
    ratio = df["prev_close"] / df["last_close"]
    hit = ok & ((ratio - 1).abs() > min_change)
    out = pd.DataFrame({
        "symbol": df.loc[hit, "symbol"],
        "ex_date": df.loc[hit, "date"].dt.date,
        "factor": ratio[hit].round(6),
        "source": "nse_prevclose",
    })
    return out[cols].reset_index(drop=True)


_SPLIT = re.compile(r"F\.?V\.?SPLT(?:FRM|FROM)?(?:RS|RE)?\.?(\d+(?:\.\d+)?)(?:/-)?TO(?:RS|RE)?\.?(\d+(?:\.\d+)?)")
_BONUS = re.compile(r"BON(?:US)?(\d+):(\d+)")


def purpose_factor(purpose: str) -> float | None:
    """Price factor for one line of NSE's corporate-action file, or None if the line is
    not a split or a bonus of ordinary shares.

    "BONUS 3:1" = 3 new shares for every 1 held → 1/4. "FVSPLT FRM RS 10 TO RS 2" → 2/10.
    "BON1:1/FVSPLTFRMRS5TORS2" (both in one line) → 1/2 × 2/5. Bonus *preference* shares
    or debentures ("SCH AGMT-BONUS NCRPS 4:1") don't change the share count."""
    p = re.sub(r"\s+", "", str(purpose or "").upper())
    f = 1.0
    if m := _SPLIT.search(p):
        old, new = float(m[1]), float(m[2])
        if old > 0 and new > 0:
            f *= new / old
    if m := _BONUS.search(p):
        new, held = int(m[1]), int(m[2])
        if new > 0 and held > 0:
            f *= held / (new + held)
    return f if f != 1.0 else None


def contradicts_prices(factor: float, last_close, open_, tolerance: float = 0.3) -> bool:
    """True when the ex-date open is nowhere near last close × factor, e.g. a split that was
    postponed after NSE's file listed it. Small bonuses can't be told apart from an ordinary
    move, so those are trusted."""
    if not (last_close and open_ and last_close > 0 and open_ > 0):
        return False
    return abs(np.log(open_ / (last_close * factor))) > tolerance


def factor_after(actions: pd.DataFrame | None, symbol: str, day, upto=None) -> float:
    """What a price noted on `day` must be multiplied by to compare it with prices on `upto`
    (default: the latest). A share count is divided by it. 1.0 when nothing happened between."""
    f = 1.0
    for r in actions_after(actions, symbol, day, upto):
        f *= r["factor"]
    return f


def shares_after(qty: float, factor: float) -> int:
    """Share count after a split/bonus with this price factor. Fractions are dropped (they are paid
    out in cash); the tiny allowance is for factors stored to 6 decimals."""
    return int(qty / factor * (1 + 2e-6) + 1e-6)


def actions_after(actions: pd.DataFrame | None, symbol: str, day, upto=None) -> list[dict]:
    """The symbol's splits/bonuses with ex-date after `day` and up to `upto`, oldest first."""
    if actions is None or len(actions) == 0:
        return []
    a = actions[actions["symbol"] == symbol]
    ex = pd.to_datetime(a["ex_date"])
    keep = ex > pd.Timestamp(day)
    if upto is not None:
        keep &= ex <= pd.Timestamp(upto)
    return a[keep].sort_values("ex_date").to_dict("records")


def apply_adjustments(raw: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of raw with OHLC (and prev_close) multiplied, and volume divided,
    by the product of every action factor whose ex-date is *after* the row's date."""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["adj_factor"] = 1.0
    if actions is not None and not actions.empty:
        acts = actions.copy()
        acts["ex_date"] = pd.to_datetime(acts["ex_date"])
        df = df.reset_index(drop=True)
        groups = df.groupby("symbol").indices
        for sym, a in acts.groupby("symbol"):
            rows = groups.get(sym)
            if rows is None:
                continue
            mask = df.index[rows]
            a = a.sort_values("ex_date")
            ex = a["ex_date"].values
            # suffix product: rev_cum[i] = product of factors[i:]
            rev_cum = np.append(np.cumprod(a["factor"].values[::-1])[::-1], 1.0)
            idx = np.searchsorted(ex, df.loc[mask, "date"].values, side="right")
            df.loc[mask, "adj_factor"] = rev_cum[idx]
    f = df["adj_factor"]
    for c in ["open", "high", "low", "close", "prev_close"]:
        if c in df:
            df[c] = df[c] * f
    if "volume" in df:
        df["volume"] = df["volume"] / f
    return df


def infer_gap_actions(rows: pd.DataFrame, known: pd.DataFrame | None = None,
                      min_gap: float = 0.4) -> pd.DataFrame:
    """Splits/bonuses that NSE did *not* flag through prev_close.

    Some files (mostly older legacy bhavcopies, and ETF unit splits) carry an
    unadjusted previous close on the ex-date, so `detect_corp_actions` can't see the
    event and the stock appears to crash 50-99% overnight. With NSE's price bands
    (20% at most for cash-only stocks), an overnight gap of more than `min_gap` (40%)
    at the open is almost always a corporate action (split, bonus, consolidation,
    demerger, large special dividend), so it is adjusted with factor = open / last close.

    Where the ISIN also changed (as it does in a face-value split or consolidation) and NSE's
    previous close already is on the new basis, that close gives the exact factor. This is how a
    stock that stopped trading for a few days first is caught (CCAVENUE, 10:1, 19 Oct 2026):
    `detect_corp_actions` only compares consecutive days.

    rows: [symbol, date, open, prev_close, last_close, last_date] and optionally [isin, last_isin],
    where last_* is the previous stored day. known: existing actions; events within 3 days of one are skipped.
    Returns [symbol, ex_date, factor, source].
    """
    cols = ["symbol", "ex_date", "factor", "source"]
    if rows.empty:
        return pd.DataFrame(columns=cols)
    r = rows.copy()
    r["date"] = pd.to_datetime(r["date"])
    ratio = r["open"] / r["last_close"]
    nse_same = r["prev_close"].isna() | ((r["prev_close"] / r["last_close"] - 1).abs() <= 0.02)
    big = (r["last_close"] > 0) & (r["open"] > 0) & ((ratio < 1 - min_gap) | (ratio > 1 / (1 - min_gap)))
    exact = pd.Series(False, index=r.index)
    if {"isin", "last_isin"} <= set(r.columns):
        exact = (r["isin"].notna() & r["last_isin"].notna() & (r["isin"] != r["last_isin"]) & ~nse_same
                 & ((r["open"] / r["prev_close"] - 1).abs() <= 0.25))
    hit = big & (nse_same | exact)
    factor = ratio.where(~exact, r["prev_close"] / r["last_close"])
    out = pd.DataFrame({"symbol": r.loc[hit, "symbol"], "ex_date": r.loc[hit, "date"], "factor": factor[hit].round(6),
                        "source": exact[hit].map({True: "nse_prevclose", False: "gap_inferred"})})
    if known is not None and not known.empty and not out.empty:
        k = known.assign(ex_date=pd.to_datetime(known["ex_date"]))[["symbol", "ex_date"]]
        m = out.reset_index().merge(k, on="symbol", how="left", suffixes=("", "_k"))
        near = (m["ex_date"] - m["ex_date_k"]).abs() <= pd.Timedelta(days=3)
        drop = set(m.loc[near, "index"])
        out = out[~out.index.isin(drop)]
    out["ex_date"] = out["ex_date"].dt.date
    return out[cols].reset_index(drop=True)
