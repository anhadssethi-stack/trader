"""The daily report: one Markdown file per run in data/reports/, readable in any editor."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..scenarios.forward import LABEL, stock_view, vs_plan

DISCLAIMER = ("Decision-support tool only. Not investment advice. The author is not a SEBI-registered "
              "investment adviser or research analyst. Scenarios are not predictions.")


def _m(x) -> str:
    if x is None or x != x:
        return "n/a"
    return f"-₹{-x:,.2f}" if x < 0 else f"₹{x:,.2f}"


def stock_closes(settings, store, symbol: str) -> pd.Series:
    px = store.adjusted_prices([symbol], series=settings["universe"]["series"])
    if px.empty:
        return pd.Series(dtype=float)
    s = px.sort_values("date").drop_duplicates("date", keep="last").set_index("date")["close"]
    s.index = pd.to_datetime(s.index)
    return s


def plan_scenarios(settings, store, plan, fund_row: dict | None) -> list[str]:
    lines = []
    for v in stock_view(stock_closes(settings, store, plan.symbol), fund_row, settings["scenarios"]):
        if not v.available:
            lines.append(f"  - {v.title}: {v.lines[0]}")
            continue
        cases = ", ".join(f"{c.name} {c.ret_pct:+.1f}% ({_m(c.price)})" for c in v.cases)
        lines.append(f"  - {v.title}, {v.horizon}: {cases}.")
        if v.kind == "trend":
            lines += [f"    - {s}" for s in vs_plan(v, plan)]
    return lines


def write_report(settings, store, run, ctx: dict) -> Path:
    from .daily import report_dir
    out_dir = report_dir(settings)
    out_dir.mkdir(parents=True, exist_ok=True)
    day = run.price_day or run.started.date()
    path = out_dir / f"{day}.md"
    L = [f"# NSE Research daily report: {day}", "", f"> {DISCLAIMER}", "",
         f"Run {run.run_id}, status **{run.status}**.", ""]
    L += ["## Run steps", "", "| Step | Status | Seconds | Note |", "|---|---|---|---|"]
    for s in run.steps:
        if s.status == "pending":
            continue
        L.append(f"| {s.name} | {s.status} | {s.seconds:.0f} | {s.message.replace('|', '/')[:160]} |")
    L += ["", "## New alerts", ""]
    L += [f"- **{a['title']}**. {a.get('detail', '')}" for a in run.alerts_new] or ["None."]
    fund = ctx.get("fund")
    fmap = {r["symbol"]: r for r in fund.to_dict("records")} if fund is not None and len(fund) else {}
    act = [p for p in run.plans if p.signal in ("BUY", "SELL")]
    from ..alerts.rules import plans_paper_only
    paper_only = plans_paper_only(settings)
    L += ["", "## BUY and SELL plans" + (" (paper only)" if paper_only else ""), ""]
    if paper_only:
        L += ["**Paper only: don't trade these with real money.** The live plans were losing money at the last "
              "review (21 Dec 2026) and nothing tested fixed them. They are still made and tracked below so any change shows up.", ""]
    if not act:
        L.append(f"None today ({len(run.plans)} candidates, all AVOID: see the Trade plans page for why).")
    for p in act:
        L += [f"### {p.signal} {p.symbol}" + (f" ({p.sector}, {p.quadrant})" if p.sector else ""), "",
              f"- Entry {_m(p.entry_low)} to {_m(p.entry_high)}, stop {_m(p.stop)}, "
              f"T1 {_m(p.t1.price if p.t1 else None)}, T2 {_m(p.t2.price if p.t2 else None)}.",
              f"- Quantity {p.qty:,} (₹{p.position_value:,.0f}); at the stop {_m(p.stop_level.pnl if p.stop_level else None)}, "
              f"at T1 {_m(p.t1.pnl if p.t1 else None)}, at T2 {_m(p.t2.pnl if p.t2 else None)} after costs.",
              *[f"- Why: {r}" for r in p.reasons], *[f"- History: {h}" for h in p.history],
              *[f"- Check: {w}" for w in p.warnings],
              f"- Forward view ({LABEL.lower()}):"]
        try:
            L += plan_scenarios(settings, store, p, fmap.get(p.symbol))
        except Exception as e:  # noqa: BLE001
            L.append(f"  - not available: {e}")
        L.append("")
    L += ["## Track record", ""]
    try:
        from ..plans import track
        L.append(track.summary_text(track.summary(track.load(store, settings),
                                                  int(settings["backtest"].get("min_trades_reliable", 30)))))
        L.append("Each past BUY/SELL plan followed forward on real prices (Track record page for the details).")
    except Exception as e:  # noqa: BLE001
        L.append(f"Not available: {e}")
    L.append("")
    for m in ctx.get("learned_made") or []:
        L += [f"## Learned monthly list, {m['day']:%d %b %Y} (paper only)", "",
              f"{', '.join(m['top'])}. The paper portfolio buys these at the next open; see the Learned list page.", ""]
    if ctx.get("scorecard_path"):
        L += ["## Monthly scorecard", "",
              f"Last month's scorecard (your trades, the app's plans and the momentum paper portfolio vs the "
              f"Nifty 500) is in {ctx['scorecard_path'].name}, and on the Scorecard page.", ""]
    sec = run.sectors
    L += ["## Sectors", ""]
    if sec is not None and len(sec):
        rising = sec[sec["rising"]]
        L.append("Rising (Leading or Improving): " + (", ".join(
            f"{r.sector} ({r.quadrant}, RS {r.rs_rank_now:+.1f})" for r in rising.itertuples()) or "none") + ".")
    else:
        L.append("Not available.")
    L += ["", f"_{DISCLAIMER}_", ""]
    path.write_text("\n".join(L), encoding="utf-8")
    return path
