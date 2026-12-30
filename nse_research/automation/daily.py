"""The daily after-close run: every step in order, each one timed and logged.

Steps: prices → scan → deals & FII/DII flows → shareholding slice → fundamentals slice →
sectors → trade plans → learned monthly list → alerts → report → notify. With daily.keep_going (the default) a
failed step is recorded, raised as an alert, and the steps that don't need it still run.
A step whose input failed is marked "skipped" with the reason. Every run is saved in the
`runs` table (Alerts page) and as a Markdown report in data/reports/.
"""
from __future__ import annotations

import logging
import time
import traceback
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from ..alerts import notify, rules, watchlist
from ..data.adjust import apply_adjustments
from ..settings import ROOT

log = logging.getLogger(__name__)


@dataclass
class Step:
    name: str
    status: str = "pending"        # ok | failed | skipped
    seconds: float = 0.0
    message: str = ""


@dataclass
class DailyRun:
    run_id: str
    started: datetime
    steps: list[Step] = field(default_factory=list)
    finished: datetime | None = None
    price_day: date | None = None
    alerts_new: list[dict] = field(default_factory=list)
    sent: dict = field(default_factory=dict)
    report_path: Path | None = None
    plans: list = field(default_factory=list)
    sectors: pd.DataFrame | None = None

    @property
    def status(self) -> str:
        if any(s.status == "failed" for s in self.steps):
            return "failed" if all(s.status != "ok" for s in self.steps) else "partial"
        return "ok"

    def summary(self) -> str:
        lines = [f"Daily run {self.run_id}: {self.status}" + (f", prices up to {self.price_day}" if self.price_day else "")]
        for s in self.steps:
            lines.append(f"  {s.status:7s} {s.name:22s} {s.seconds:6.1f}s  {s.message}")
        lines.append(f"  {len(self.alerts_new)} new alert(s)" + (f"; sent: {self.sent}" if self.sent else ""))
        if self.report_path:
            lines.append(f"  report: {self.report_path}")
        return "\n".join(lines)

    def to_record(self) -> dict:
        return {"run_id": self.run_id, "started": self.started, "finished": self.finished,
                "status": self.status, "price_day": self.price_day,
                "steps": [s.__dict__ for s in self.steps]}


def expected_price_day(now: datetime, ready_hour: int = 18) -> date:
    """The latest weekday whose bhavcopy should be out by `now` (NSE publishes after ~18:00 IST)."""
    d = now.date() if now.hour >= ready_hour else now.date() - timedelta(days=1)
    while d.weekday() >= 5:
        d -= timedelta(days=1)
    return d


def _raw_closes(store, symbols: list[str], series: list[str] | str) -> pd.DataFrame:
    """Last two closes per symbol (what your broker shows), for price-level alerts. On a split's
    ex-date the previous close is adjusted, so the split itself doesn't cross a level."""
    if not symbols:
        return pd.DataFrame(columns=["symbol", "close", "prev_close"])
    ser = [series] if isinstance(series, str) else list(series)
    ph, sp = ",".join("?" * len(symbols)), ",".join("?" * len(ser))
    df = store.q(f"""SELECT symbol, date, close FROM (
                       SELECT symbol, date, close, row_number() OVER (PARTITION BY symbol ORDER BY date DESC) rn
                       FROM prices WHERE symbol IN ({ph}) AND series IN ({sp})) WHERE rn <= 2""",
                 [*symbols, *ser])
    df = apply_adjustments(df, store.corp_actions(symbols))
    out = []
    for sym, g in df.sort_values("date").groupby("symbol"):
        out.append({"symbol": sym, "close": float(g["close"].iloc[-1]),
                    "prev_close": float(g["close"].iloc[-2]) if len(g) > 1 else float("nan")})
    return pd.DataFrame(out, columns=["symbol", "close", "prev_close"])


def _bars_since(store, trades: list[dict], series) -> dict:
    """Every stored day since each symbol's earliest entry (oldest first), split/bonus-adjusted, for
    exit alerts. All days, not just the latest: a day's prices can load late."""
    if not trades:
        return {}
    ser = [series] if isinstance(series, str) else list(series)
    syms = sorted({t["symbol"] for t in trades})
    px = store.raw_prices(syms, min(date.fromisoformat(t["entry_date"]) for t in trades), ser)
    if px.empty:
        return {}
    px = apply_adjustments(px, store.corp_actions(syms))
    return {sym: g.sort_values("date")[["date", "close", "high", "low"]].to_dict("records")
            for sym, g in px.groupby("symbol")}


def run_daily(settings, store, now: datetime | None = None, fetch: bool = True,
              send: bool = True) -> DailyRun:
    """fetch=False skips every network step (prices, deals, filings, fundamentals): useful to
    rebuild plans, alerts and the report from data already stored."""
    from ..backtest.stats import setup_summary_table
    from ..data.pipeline import Pipeline
    from ..fundamentals.screen import build_screen
    from ..plans.trade_plan import build_plans
    from ..scanner.engine import run_scan
    from ..sectors.rotation import load_view

    now = now or datetime.now()
    run = DailyRun(run_id=now.strftime("%Y-%m-%d_%H%M%S"), started=now)
    keep_going = settings["daily"].get("keep_going", True)
    pipe = Pipeline(settings, store)
    ctx: dict = {}
    acfg = settings["alerts"]

    def step(name: str, fn, needs: tuple[str, ...] = ()):
        s = Step(name)
        run.steps.append(s)
        bad = [n for n in needs if ctx.get(f"ok:{n}") is False]
        if bad or (not keep_going and any(x.status == "failed" for x in run.steps[:-1])):
            s.status, s.message = "skipped", ("needs " + ", ".join(bad) if bad else "an earlier step failed")
            ctx[f"ok:{name}"] = False
            return None
        t0 = time.time()
        try:
            res = fn()
            s.status, s.message = "ok", (res if isinstance(res, str) else "")
            ctx[f"ok:{name}"] = True
            return res
        except Exception as e:  # noqa: BLE001 - one failing step must not stop the run
            s.status, s.message = "failed", f"{type(e).__name__}: {e}"[:500]
            log.error("daily step %s failed:\n%s", name, traceback.format_exc())
            ctx[f"ok:{name}"] = False
            return None
        finally:
            s.seconds = time.time() - t0

    # ------------------------------------------------------------------ data
    if fetch:
        def prices():
            rep = pipe.update()
            ctx["price_report"] = rep
            if rep.errors:
                raise RuntimeError(f"{len(rep.errors)} fetch error(s); first: {rep.errors[0]}")
            return rep.summary().replace("\n", "; ")
        step("prices", prices)
    run.price_day = store.last_price_date()

    def scan():
        df = run_scan(settings, store, pipe.scan_symbols())
        return f"{len(df)} stocks scanned"
    step("scan", scan)

    if fetch:
        from ..fundamentals.pipeline import update_fundamentals
        from ..smartmoney import pipeline as sm
        nse, srep = sm.client(settings), sm.SmartReport()
        lim = settings["smart_money"]["daily_limit"]

        def deals_flows():
            sm.update_deals(settings, store, nse, srep)
            sm.update_flows(store, nse, srep)
            return srep.summary().replace("\n", "; ")
        step("deals and flows", deals_flows)
        step("shareholding", lambda: (sm.update_shareholding(settings, store, nse, pipe.scan_symbols(), srep,
                                                             limit=lim), srep.summary().replace("\n", "; "))[1])
        step("fundamentals", lambda: update_fundamentals(settings, store, pipe.scan_symbols(),
                                                         limit=lim).summary().replace("\n", "; "))

    # ------------------------------------------------------------------ analysis
    def sectors():
        view = load_view(settings, store)
        run.sectors = view.table
        ctx["view"] = view
        rising = view.table[view.table["rising"]]["sector"].tolist() if len(view.table) else []
        return f"{len(view.table)} sectors; rising: {', '.join(rising) or 'none'}"
    step("sectors", sectors)

    def plans():
        day, scan_df = store.latest_scan()
        if scan_df.empty or "setups_today" not in scan_df:
            raise RuntimeError("the latest scan has no setup data")
        runs = store.backtest_runs()
        tab = None
        if not runs.empty:
            tr, gr, meta = store.load_backtest(runs["run_id"].iloc[0])
            tab = setup_summary_table(tr, gr, settings, meta.get("setups")) if not tr.empty else None
        fund = build_screen(settings, store)
        ctx["fund"] = fund
        view = ctx.get("view")
        ps = build_plans(scan_df, settings, tab, fund, view.table if view is not None else None)
        run.plans = ps
        prev_days = [d for d in store.plan_days() if d < day]
        ctx["prev_plans"] = store.plans_on(prev_days[-1])[1] if prev_days else []
        store.save_plans(day, [p.to_dict() for p in ps])
        ctx["plan_day"] = day
        n = pd.Series([p.signal for p in ps], dtype=object).value_counts().to_dict()
        return ", ".join(f"{k} {v}" for k, v in n.items()) or "no candidates"
    step("trade plans", plans, needs=("scan",))

    def learned_list():
        from ..momentum import learned
        if not (settings.get("learned") or {}).get("enabled"):
            return "off (learned.enabled)"
        msg, ctx["learned_made"] = learned.update(settings, store)
        return msg
    step("learned monthly list", learned_list, needs=("prices",))

    # ------------------------------------------------------------------ alerts, report, notify
    def trade_exit_alerts():
        from ..portfolio import trades as tj
        book = tj.load(settings)
        opn = [t for t in book if t["status"] == "open"]
        if not opn:
            return []
        before = [list(t.get("events") or []) for t in opn]
        series = settings["universe"]["series"]
        bars = _bars_since(store, opn, series)
        plans_today = [p.to_dict() for p in run.plans] if ctx.get("ok:trade plans") else []
        out = tj.check_exits(tj.adjusted(opn, store, series), bars, plans_today, settings["costs"],
                             settings["profile"].get("holding_days_max"), run.price_day or now.date())
        if [t.get("events") or [] for t in opn] != before:
            tj.save(settings, book)
        return out

    def make_alerts():
        from ..smartmoney.tracker import recent_deals
        al: list[dict] = []
        if ctx.get("ok:trade plans"):
            al += rules.new_signals([p.to_dict() for p in run.plans], ctx.get("prev_plans", []),
                                    paper_only=rules.plans_paper_only(settings))
        al += rules.learned_lists(ctx.get("learned_made") or [])
        wl = watchlist.load(settings)
        if wl:
            syms = sorted({str(w["symbol"]).upper() for w in wl})
            al += rules.price_levels(watchlist.in_todays_terms(wl, store.corp_actions(syms)), _raw_closes(store, syms, settings["universe"]["series"]))
        al += trade_exit_alerts()
        if run.sectors is not None:
            al += rules.sector_turns(run.sectors)
        if run.price_day:
            deals = recent_deals(store.deals_all(), settings["smart_money"]["investors"], 7, run.price_day)
            al += rules.investor_deals(deals, run.price_day)
        exp = expected_price_day(now)
        rep = ctx.get("price_report")
        holiday = rep is not None and str(rep.prices.get(exp, "")) == "holiday"
        al += rules.run_problems([s.__dict__ for s in run.steps], run.price_day,
                                 None if (holiday or not fetch) else exp)
        al = rules.filter_kinds(al, acfg.get("kinds", {}))
        day = run.price_day or now.date()
        run.alerts_new = store.add_alerts(day, al)
        return f"{len(al)} alert(s), {len(run.alerts_new)} new"
    step("alerts", make_alerts)

    def scorecard():
        from .. import scorecard as sc
        if not sc.params(settings)["write_monthly_report"]:
            return "off (scorecard.write_monthly_report)"
        p = sc.write_month_report(settings, store, report_dir(settings))
        ctx["scorecard_path"] = p
        return f"wrote {p.name}" if p else "nothing new (last month already written, or nothing to score)"
    step("scorecard", scorecard)

    def report():
        from .report import write_report
        run.report_path = write_report(settings, store, run, ctx)
        return str(run.report_path)
    step("report", report)
    run.finished = datetime.now()

    if send and run.alerts_new:
        def do_send():
            run.sent = notify.send(run.alerts_new, run.price_day, acfg)
            store.mark_sent(run.price_day or now.date(), [(a["kind"], a["key"]) for a in run.alerts_new],
                            ", ".join(f"{k}: {v}" for k, v in run.sent.items()))
            return ", ".join(f"{k} {v}" for k, v in run.sent.items()) or "no channel enabled"
        step("notify", do_send)
    run.finished = datetime.now()
    store.save_run(run.to_record())
    return run


def report_dir(settings) -> Path:
    p = Path(settings["daily"]["report_dir"])
    return p if p.is_absolute() else ROOT / p
