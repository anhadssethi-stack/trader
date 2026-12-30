"""NSE Research dashboard: scanner, trade plans, momentum, sectors, scenarios, alerts, charts, fundamentals,
smart money, backtests.

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nse_research.backtest.setups import SETUP_BY_ID  # noqa: E402
from nse_research.backtest.stats import (portfolio_curve, probability_sentence, setup_summary_table,  # noqa: E402
                                         summarize, walk_forward, warnings_for, wilson, yearly, oos_split)
from nse_research.data.store import Store  # noqa: E402
from nse_research.indicators.levels import find_levels  # noqa: E402
from nse_research.scanner.engine import analyse_symbol  # noqa: E402
from nse_research.settings import load_settings  # noqa: E402

DISCLAIMER = (
    "**Decision-support tool only. This is not investment advice and the author is not a "
    "SEBI-registered investment adviser or research analyst.** Signals describe what the data "
    "shows; they do not predict outcomes. Data comes from free, unofficial sources and can be "
    "late, wrong or missing. Check prices with your broker before acting."
)

st.set_page_config(page_title="NSE Research", page_icon="📈", layout="wide")
S = load_settings()
DB = Path(os.environ.get("NSE_RESEARCH_DB") or S.path("db_path"))


# The DB is opened briefly for each read and closed again, so the daily job can
# write to it while the dashboard is open (DuckDB allows one writer at a time).
def _with_store(fn):
    if not DB.exists():
        return None
    try:
        st_ = Store(DB, read_only=True)
    except Exception as e:  # noqa: BLE001 - usually the daily job holds the write lock
        st.error(f"Database is busy (the daily update may be running). Try Reload in a minute. ({e})")
        st.stop()
    try:
        return fn(st_)
    finally:
        st_.close()


@st.cache_data(ttl=300)
def load_overview():
    def f(s: Store):
        run_date, scan = s.latest_scan()
        return {
            "run_date": run_date, "scan": scan, "demo": s.get_meta("demo") == "1",
            "last_update": s.get_meta("last_update"), "last_price": s.last_price_date(),
            "skipped": s.get_meta("last_scan_skipped"),
        }
    return _with_store(f)


@st.cache_data(ttl=300)
def load_symbol(symbol: str):
    def f(s: Store):
        px = s.adjusted_prices([symbol], series=S["universe"]["series"])
        b = s.index_prices(S["benchmark"]["index_name"])
        ca = s.corp_actions([symbol])
        return px, b, ca
    return _with_store(f)


@st.cache_data(ttl=120)
def load_health():
    def f(s: Store):
        summary = s.q("""SELECT dataset, source, status, count(*) AS attempts, max(day) AS latest_day
                         FROM fetch_log GROUP BY ALL ORDER BY dataset, source, status""")
        problems = s.q("""SELECT ts, day, dataset, source, status, message FROM fetch_log
                          WHERE status IN ('error', 'empty') ORDER BY ts DESC LIMIT 200""")
        coverage = s.q("""SELECT source, count(DISTINCT date) AS days, min(date) AS first, max(date) AS last,
                                 count(*) AS rows FROM prices GROUP BY source ORDER BY source""")
        dcov = s.q("""SELECT source, count(DISTINCT date) AS days, min(date) AS first, max(date) AS last
                      FROM delivery GROUP BY source""")
        icov = s.q("""SELECT index_name, source, count(*) AS days, min(date) AS first, max(date) AS last
                      FROM index_prices WHERE index_name = ? GROUP BY ALL""", [S["benchmark"]["index_name"]])
        ca = s.q("SELECT * FROM corp_actions ORDER BY ex_date DESC LIMIT 200")
        uni = s.q("SELECT index_name, count(*) AS symbols, max(as_of) AS as_of FROM universe GROUP BY ALL")
        fno = s.q("SELECT count(*) AS symbols, max(as_of) AS as_of FROM fno")
        return dict(summary=summary, problems=problems, coverage=coverage, dcov=dcov, icov=icov,
                    ca=ca, uni=uni, fno=fno)
    return _with_store(f)


@st.cache_data(ttl=300)
def load_fundamentals_screen():
    from nse_research.fundamentals.screen import build_screen
    return _with_store(lambda s: build_screen(S, s))


@st.cache_data(ttl=300)
def load_fund_detail(symbol: str):
    return _with_store(lambda s: s.load_fundamentals(symbol))


@st.cache_data(ttl=300)
def load_smart_money():
    def f(s: Store):
        return dict(shareholding=s.shareholding_all(), holders=s.holders_all(), deals=s.deals_all(),
                    flows=s.flows_all(),
                    shp_checked=s.q("SELECT max(value) AS v FROM meta WHERE key LIKE 'shp_checked:%'")["v"].iloc[0])
    return _with_store(f)


@st.cache_data(ttl=120)
def load_runs_alerts():
    def f(s: Store):
        try:
            return s.runs(30), s.alerts(500)
        except Exception:  # noqa: BLE001 - tables appear after the first Phase 5 daily run
            return pd.DataFrame(), pd.DataFrame()
    return _with_store(f)


@st.cache_data(ttl=600)
def load_sector_history(sector: str):
    from nse_research.scenarios.forward import sector_history
    return _with_store(lambda s: sector_history(S, s, sector, years=10))


@st.cache_data(ttl=300)
def load_sectors():
    from nse_research.sectors.rotation import load_view
    return _with_store(lambda s: load_view(S, s))


def load_plans(ov):
    """Trade plans for today's candidates (cheap once the pieces above are cached)."""
    from nse_research.plans.trade_plan import build_plans
    view = load_sectors()
    return build_plans(ov["scan"], S, load_bt_summary(), load_fundamentals_screen(),
                       view.table if view is not None else None)


def header(ov):
    st.warning(DISCLAIMER, icon="⚠️")
    if ov and ov["demo"]:
        st.error("DEMO DATA: every number on this screen is randomly generated. Run the real "
                 "data commands in the README to use NSE data.", icon="🧪")


def fmt_list(x) -> str:
    return ", ".join(x) if isinstance(x, list) else ""


# ------------------------------------------------------------------ pages
def page_scanner(ov):
    st.header("Technical scanner")
    scan: pd.DataFrame = ov["scan"]
    if scan.empty:
        st.info("No scan yet. Run `python -m nse_research.cli daily` (see README).")
        return
    st.caption(f"Scan of {len(scan)} stocks using data up to **{ov['run_date']}**. "
               f"Last data update: {ov['last_update']}. Skipped: {ov['skipped']}. "
               "Counts are just the number of signals that fired, not a score. Open a stock to see every reason.")

    all_sigs = sorted({sig["label"] for row in scan["signals"] for sig in row})
    c1, c2, c3, c4 = st.columns([1.2, 2, 2, 1])
    side = c1.radio("Show", ["Bullish", "Bearish", "All"], horizontal=True)
    need = c2.multiselect("Must have all of these signals", all_sigs)
    inds = c3.multiselect("Industry", sorted(scan["industry"].dropna().unique()))
    fno_only = c4.checkbox("F&O only", value=(side == "Bearish"),
                           help="Multi-day shorts need F&O. Bearish setups on non-F&O stocks can't be shorted for a swing hold.")
    min_n = st.slider("Minimum number of signals on that side", 0, 6, 1 if side != "All" else 0)

    df = scan.copy()
    if side == "Bullish":
        df = df[df["n_bullish"] >= min_n].sort_values(["n_bullish", "n_bearish"], ascending=[False, True])
    elif side == "Bearish":
        df = df[df["n_bearish"] >= min_n].sort_values(["n_bearish", "n_bullish"], ascending=[False, True])
    if need:
        df = df[df["signals"].apply(lambda s: set(need) <= {x["label"] for x in s})]
    if inds:
        df = df[df["industry"].isin(inds)]
    if fno_only:
        df = df[df["fno"]]

    fs = load_fundamentals_screen()
    if fs is not None and not fs.empty:
        fsi = fs.set_index("symbol")
        df = df.assign(f_red=df["symbol"].map(fsi["n_red"]), f_green=df["symbol"].map(fsi["n_green"]))
        max_red = st.slider("Maximum fundamental red flags (stocks without fundamentals are kept)", 0, 8, 8)
        df = df[df["f_red"].isna() | (df["f_red"] <= max_red)]
    rs_cols = [f"rs{n}" for n in S["scanner"]["rs_lookbacks"]]
    view = pd.DataFrame({
        "Symbol": df["symbol"], "Company": df["company"], "Industry": df["industry"],
        "Close": df["close"], "Chg %": df["change_pct"], "RSI": df["rsi"],
        "Vol × avg": df["vol_ratio"], "Deliv %": df["deliv_pct"],
        **{f"RS {c[2:]}d": df[c] for c in rs_cols if c in df},
        "ATR %": df["atr_pct"], "# Bull": df["n_bullish"], "# Bear": df["n_bearish"],
        "Bullish signals": df["bullish"].apply(fmt_list), "Bearish signals": df["bearish"].apply(fmt_list),
        "Info": df["info"].apply(fmt_list), "F&O": df["fno"], "Stale": df.get("stale", False),
        **({"Fund. red": df["f_red"], "Fund. green": df["f_green"]} if "f_red" in df else {}),
    })
    st.write(f"**{len(view)}** stocks match.")
    st.dataframe(
        view, hide_index=True, width="stretch", height=520,
        column_config={
            "Close": st.column_config.NumberColumn(format="%.2f"),
            "Chg %": st.column_config.NumberColumn(format="%.2f"),
            "RSI": st.column_config.NumberColumn(format="%.1f"),
            "Vol × avg": st.column_config.NumberColumn(format="%.2f"),
            "Deliv %": st.column_config.NumberColumn(format="%.1f"),
            "ATR %": st.column_config.NumberColumn(format="%.2f"),
            **{f"RS {c[2:]}d": st.column_config.NumberColumn(format="%+.1f",
                                                            help="Stock return minus benchmark return, % points")
               for c in rs_cols},
            "Stale": st.column_config.CheckboxColumn(help="Latest bar is older than the newest market day stored"),
        },
    )
    st.download_button("Download as CSV", view.to_csv(index=False), "scan.csv", "text/csv")

    st.subheader("Why each stock is listed")
    pick = st.selectbox("Stock", df["symbol"].tolist(), index=None, placeholder="Choose a stock to see every reason")
    if pick:
        show_reasons(df[df["symbol"] == pick].iloc[0])
        if st.button(f"Open {pick} chart"):
            st.session_state["symbol"] = pick
            st.session_state["nav_to"] = "Stock chart"
            st.rerun()


def show_reasons(row):
    sigs = row["signals"]
    for side, icon in (("bullish", "🟢"), ("bearish", "🔴"), ("info", "⚪")):
        items = [s for s in sigs if s["side"] == side]
        if items:
            st.markdown(f"**{icon} {side.title()}**")
            for s in items:
                st.markdown(f"- **{s['label']}**: {s['reason']}")
    if not sigs:
        st.write("No rule fired for this stock today.")
    setups = row.get("setups_today") or []
    if isinstance(setups, list) and setups:
        st.markdown("**Backtested setups that fired today**")
        tab = load_bt_summary()
        for sid in setups:
            su = SETUP_BY_ID.get(sid)
            name = su.name if su else sid
            if su and su.side == "short" and not row.get("short_possible", False):
                st.markdown(f"- **{name}**: short setup, but this stock is not in F&O, so it can't be shorted for a swing hold.")
                continue
            hit = tab[tab["setup"] == sid] if tab is not None and not tab.empty else None
            if hit is None or hit.empty:
                st.markdown(f"- **{name}**: no backtest yet (run `python -m nse_research.cli backtest`).")
            else:
                st.markdown(f"- **{name}**: " + probability_sentence(hit.iloc[0], S["backtest"]["target_r"], S["backtest"]))
    if row.get("n_bearish", 0) and not row.get("short_possible", False):
        st.caption("Bearish signals here can't be used as a multi-day short: the stock is not in F&O "
                   "(cash-market shorts must be squared off the same day). Treat them as exit/avoid.")
    show_fund_flags(row["symbol"])
    show_smart_money_for(row["symbol"])
    if isinstance(setups, list) and setups:
        from nse_research.plans.trade_plan import build_plan
        fs = load_fundamentals_screen()
        f = fs[fs["symbol"] == row["symbol"]].iloc[0].to_dict() if fs is not None and not fs.empty \
            and row["symbol"] in set(fs["symbol"]) else None
        view = load_sectors()
        sec = None
        if view is not None and not view.table.empty and row.get("industry") in set(view.table["sector"]):
            sec = view.table[view.table["sector"] == row.get("industry")].iloc[0].to_dict()
        st.markdown("**Trade plan**")
        paper_only_banner("This plan is")
        show_plan(build_plan(row, S, load_bt_summary(), f, sec))


def show_fund_flags(sym: str):
    fs = load_fundamentals_screen()
    if fs is None or fs.empty or sym not in set(fs["symbol"]):
        st.caption("No fundamentals stored for this stock yet (run `python -m nse_research.cli fundamentals`).")
        return
    r = fs[fs["symbol"] == sym].iloc[0]
    st.markdown(f"**Fundamentals** ({r['source']}, {r['basis']}, fetched {r['fetched']})")
    if not r["flags"]:
        st.markdown("- No red or green fundamental flag.")
    for fl in sorted(r["flags"], key=lambda x: x["side"] != "red"):
        st.markdown(f"- {'🔴' if fl['side'] == 'red' else '🟢'} **{fl['label']}**: {fl['reason']}")


def show_smart_money_for(sym: str):
    sm = load_smart_money()
    if sm is None:
        return
    from nse_research.smartmoney.tracker import holder_changes, recent_deals, stake_changes
    c = S["smart_money"]
    stakes = stake_changes(sm["shareholding"][sm["shareholding"]["symbol"] == sym], c["min_stake_change_pp"])
    hold = holder_changes(sm["holders"][sm["holders"]["symbol"] == sym], c["investors"], c["min_holder_change_pp"])
    deals = recent_deals(sm["deals"][sm["deals"]["symbol"] == sym], c["investors"], c["deals_lookback_days"])
    if stakes.empty and hold.empty and deals.empty:
        return
    st.markdown("**Smart money** (delayed data: shareholding is quarterly; deals are end of day)")
    for r in stakes.itertuples():
        st.markdown(f"- {r.holder} {'raised' if r.change_pp > 0 else 'cut'} their stake "
                    f"{r.prev_pct:.2f}% → {r.pct:.2f}% ({r.change_pp:+.2f} pts) in the quarter to "
                    f"{pd.Timestamp(r.quarter_end):%d %b %Y}.")
    for r in hold.head(8).itertuples():
        who = f"{r.holder}" + (f" ({r.known_investor})" if isinstance(r.known_investor, str) else "")
        st.markdown(f"- {who}: {r.event}, {_pct(r.prev_pct, 2)} → {_pct(r.pct, 2)} "
                    f"(quarter to {pd.Timestamp(r.quarter_end):%d %b %Y}).")
    for r in deals.head(8).itertuples():
        st.markdown(f"- {pd.Timestamp(r.date):%d %b %Y} {r.kind} deal: {r.client} "
                    f"{'bought' if r.side == 'BUY' else 'sold'} {r.qty:,.0f} shares at ₹{r.price:,.2f} "
                    f"(₹{r.value_cr:,.1f} Cr).")


def page_chart(ov):
    st.header("Stock chart")
    scan = ov["scan"]
    syms = sorted(scan["symbol"]) if not scan.empty else []
    default = st.session_state.get("symbol")
    sym = st.selectbox("Stock", syms, index=syms.index(default) if default in syms else None,
                       placeholder="Choose a stock")
    if not sym:
        return
    px, bench, ca = load_symbol(sym)
    if px.empty:
        st.info("No prices stored for this stock.")
        return
    cfg = S["scanner"]
    bser = bench.set_index("date")["close"] if not bench.empty else None
    d, summ = analyse_symbol(px, cfg, bser)
    years = st.select_slider("Window", options=[0.5, 1, 2, 3, 5, 10], value=1, format_func=lambda y: f"{y} y")
    d = d[d["date"] >= d["date"].max() - pd.Timedelta(days=int(365 * years))]

    meta = scan[scan["symbol"] == sym].iloc[0] if sym in set(scan["symbol"]) else None
    if meta is not None:
        st.caption(f"{meta['company'] or ''} · {meta['industry'] or ''} · "
                   f"{'F&O stock' if meta['fno'] else 'Not in F&O'} · data source of last bar: {summ['source']}")
    m = st.columns(6)
    m[0].metric("Close", f"{summ['close']:,.2f}", f"{summ['change_pct']:+.2f}%" if summ["change_pct"] is not None else None)
    m[1].metric("RSI", f"{summ['rsi']:.1f}" if summ["rsi"] else "n/a")
    m[2].metric("ATR", f"{summ['atr']:,.2f}" if summ["atr"] else "n/a",
                f"{summ['atr_pct']:.2f}% of price" if summ["atr_pct"] else None, delta_color="off")
    m[3].metric("Volume × 20d avg", f"{summ['vol_ratio']:.2f}" if summ["vol_ratio"] else "n/a")
    m[4].metric("Delivery %", f"{summ['deliv_pct']:.1f}" if summ["deliv_pct"] else "n/a",
                f"avg {summ['deliv_avg']:.1f}" if summ["deliv_avg"] else None, delta_color="off")
    rsk = f"rs{cfg['rs_lookbacks'][0]}"
    m[5].metric(f"RS vs {S['benchmark']['index_name']} ({cfg['rs_lookbacks'][0]}d)",
                f"{summ[rsk]:+.1f} pts" if summ.get(rsk) is not None else "n/a")

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.02,
                        row_heights=[0.55, 0.15, 0.15, 0.15])
    fig.add_trace(go.Candlestick(x=d["date"], open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="Price", showlegend=False), 1, 1)
    for n, color in zip(cfg["dma_periods"], ["#1f77b4", "#ff7f0e", "#9467bd"]):
        fig.add_trace(go.Scatter(x=d["date"], y=d[f"dma{n}"], name=f"{n} DMA", line=dict(width=1.2, color=color)), 1, 1)
    levels = find_levels(d, cfg["pivot_window"], cfg["sr_lookback_days"], cfg["sr_cluster_atr"], summ["atr"])
    close = summ["close"]
    strong = [lv for lv in levels if lv.touches >= 2] or levels  # single-touch pivots are noise
    for lv in sorted(strong, key=lambda lv: abs(lv.price - close))[:6]:
        fig.add_hline(y=lv.price, line_dash="dot", line_width=1,
                      line_color="green" if lv.price < close else "red",
                      annotation_text=f"{'S' if lv.price < close else 'R'} {lv.price:,.1f} ×{lv.touches}",
                      annotation_position="right", row=1, col=1)
    fig.add_trace(go.Bar(x=d["date"], y=d["volume"], name="Volume", marker_color="#999"), 2, 1)
    fig.add_trace(go.Scatter(x=d["date"], y=d["vol_avg"], name="20d avg vol", line=dict(width=1, color="black")), 2, 1)
    fig.add_trace(go.Scatter(x=d["date"], y=d["rsi"], name="RSI", line=dict(width=1.2, color="#8c564b")), 3, 1)
    for y in (cfg["rsi_oversold"], 50, cfg["rsi_overbought"]):
        fig.add_hline(y=y, line_dash="dot", line_width=0.8, line_color="#aaa", row=3, col=1)
    fig.add_trace(go.Bar(x=d["date"], y=d["macd_hist"], name="MACD hist", marker_color="#bbb"), 4, 1)
    fig.add_trace(go.Scatter(x=d["date"], y=d["macd"], name="MACD", line=dict(width=1.2, color="#1f77b4")), 4, 1)
    fig.add_trace(go.Scatter(x=d["date"], y=d["macd_signal"], name="Signal", line=dict(width=1.2, color="#d62728")), 4, 1)
    fig.update_layout(height=820, xaxis_rangeslider_visible=False, margin=dict(l=10, r=60, t=10, b=10),
                      legend=dict(orientation="h", y=1.02))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    st.plotly_chart(fig, width="stretch")

    st.subheader("Signals today and why")
    show_reasons(pd.Series({**(meta.to_dict() if meta is not None else {}), **summ, "symbol": sym,
                            "short_possible": meta["short_possible"] if meta is not None else False}))
    views = stock_scenarios(sym)
    if views:
        show_scenarios(views)
    if "deliv_pct" in d and d["deliv_pct"].notna().any():
        with st.expander("Delivery % history"):
            st.line_chart(d.set_index("date")[["deliv_pct", "deliv_avg"]])
    if ca is not None and not ca.empty:
        with st.expander("Corporate actions applied to this chart (split/bonus adjustment)"):
            st.dataframe(ca, hide_index=True)


def page_health(_ov):
    st.header("Data health")
    h = load_health()
    if h is None:
        st.info("No database yet.")
        return
    st.caption("Every download attempt is logged. If a source fails the next one is tried; "
               "anything still missing is retried on the next run.")
    c1, c2 = st.columns(2)
    c1.subheader("Price coverage by source")
    c1.dataframe(h["coverage"], hide_index=True)
    c2.subheader("Delivery coverage")
    c2.dataframe(h["dcov"], hide_index=True)
    c1.subheader("Benchmark coverage")
    c1.dataframe(h["icov"], hide_index=True)
    c2.subheader("Lists")
    c2.dataframe(h["uni"], hide_index=True)
    c2.dataframe(h["fno"].assign(list="F&O"), hide_index=True)
    st.subheader("Fetch attempts")
    st.dataframe(h["summary"], hide_index=True, width="stretch")
    st.subheader("Recent problems")
    if h["problems"].empty:
        st.success("No errors logged.")
    else:
        st.dataframe(h["problems"], hide_index=True, width="stretch")
    st.subheader("Detected corporate actions (latest 200)")
    st.dataframe(h["ca"], hide_index=True, width="stretch")


@st.cache_data(ttl=600)
def load_bt_runs():
    r = _with_store(lambda s: s.backtest_runs())
    return r if r is not None else pd.DataFrame()


@st.cache_data(ttl=600)
def load_bt(run_id: str):
    return _with_store(lambda s: s.load_backtest(run_id))


@st.cache_data(ttl=600)
def load_bt_summary(run_id: str | None = None):
    runs = load_bt_runs()
    if runs.empty:
        return None
    run_id = run_id or runs["run_id"].iloc[0]
    trades, grid, meta = load_bt(run_id)
    return setup_summary_table(trades, grid, S, meta.get("setups")) if not trades.empty else None


def _pct(x, nd=1):
    return "n/a" if x is None or x != x else f"{x:.{nd}f}%"


def _num(x, nd=2):
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def page_backtest(_ov):
    st.header("Backtest")
    runs = load_bt_runs()
    if runs.empty:
        st.info("No backtest yet. Run `python -m nse_research.cli backtest` (a few minutes), then press Reload data.")
        return
    run_id = st.selectbox("Run", runs["run_id"].tolist(), index=0)
    trades, grid, meta = load_bt(run_id)
    tab = load_bt_summary(run_id)
    bt = S["backtest"]
    p = meta.get("params", bt)
    st.caption(
        f"Data {meta.get('data_first')} to {meta.get('data_last')}, {meta.get('symbols_tested')} symbols. "
        f"Entry next day's open; stop {p['stop_atr']}× ATR; target {p['target_r']}R; time exit after "
        f"{p['max_hold_days']} days; slippage {p['slippage_bps']} bps each side; all Indian costs included. "
        f"Longs = cash delivery, shorts = stock futures on F&O stocks only. "
        f"Only stocks with ≥ ₹{p['min_avg_turnover_cr']} cr average daily turnover *on the signal day*"
        + (f", and among the {meta.get('top_n')} most-traded stocks that day." if meta.get("universe") == "top_turnover"
           else "."))
    with st.expander("How to read this"):
        st.markdown(
            "- **Win rate** is net of costs, with its 95% range. A wide range means few trades.\n"
            "- **Expectancy** is the average result per trade in R (1R = the amount risked). "
            "+0.2R means you made 0.2× your risk per trade on average.\n"
            "- **Max drawdown** replays the trades as one account with your capital, risk and 10% cap "
            "(at most 10 positions at once). It is the worst fall from a peak.\n"
            "- **Out-of-sample** = the last 30% of the period. **Walk-forward** = each year, stop and target "
            "were chosen from the previous 3 years only, then tested on that year. They cover different "
            "years; **Same years, fixed stop/target** shows the default settings over the walk-forward years, "
            "so you can see whether re-picking stop/target helped or the years were simply better.\n"
            "- Fewer than 30 trades is labelled **LOW** confidence. These are historical frequencies, not "
            "predictions.")
    if tab is None or tab.empty:
        st.warning("This run produced no trades.")
        return
    side = st.radio("Side", ["All", "Long", "Short"], horizontal=True)
    t2 = tab if side == "All" else tab[tab["side"] == side.lower()]
    view = pd.DataFrame({
        "Setup": t2["name"], "Side": t2["side"], "Trades": t2["trades"],
        "Win rate": t2["win_rate"], "95% range": t2.apply(lambda r: f"{r.win_ci_low:.0f}–{r.win_ci_high:.0f}%"
                              if r.trades else "", axis=1),
        "Expectancy (R)": t2["expectancy_r"], "Expectancy %": t2["expectancy_pct"],
        "Avg win %": t2["avg_win_pct"], "Avg loss %": t2["avg_loss_pct"],
        "Profit factor": t2["profit_factor"], "Max DD %": t2["max_dd_pct"],
        f"Hit {p['target_r']}R before stop": t2["target_before_stop_pct"],
        "Out-of-sample (R)": t2["oos_expectancy_r"], "Walk-forward (R)": t2["wf_expectancy_r"],
        "Same years, fixed stop/target (R)": t2["wf_fixed_expectancy_r"],
        "Confidence": t2["confidence"],
    })
    st.dataframe(view, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.2f") for c in
        ["Expectancy (R)", "Expectancy %", "Avg win %", "Avg loss %", "Profit factor", "Out-of-sample (R)",
         "Walk-forward (R)", "Same years, fixed stop/target (R)"]} | {c: st.column_config.NumberColumn(format="%.1f") for c in
                                 ["Win rate", "Max DD %", f"Hit {p['target_r']}R before stop"]})

    st.subheader("Setup detail")
    names = dict(zip(t2["name"], t2["setup"]))
    pick = st.selectbox("Setup", list(names), index=0)
    sid = names[pick]
    row = t2[t2["setup"] == sid].iloc[0]
    su = SETUP_BY_ID.get(sid)
    st.markdown(f"**Rule:** {su.logic if su else sid}")
    st.info(probability_sentence(row, p["target_r"], bt))
    for w in warnings_for(row, bt):
        st.warning(w)
    if not row.trades:
        return
    tr = trades[trades["setup"] == sid]
    m = st.columns(6)
    m[0].metric("Trades", f"{row.trades:,}")
    m[1].metric("Win rate", _pct(row.win_rate), f"range {row.win_ci_low:.0f}–{row.win_ci_high:.0f}%", delta_color="off")
    m[2].metric("Expectancy", f"{row.expectancy_r:+.2f}R", f"{row.expectancy_pct:+.2f}% per trade", delta_color="off")
    m[3].metric("Profit factor", _num(row.profit_factor))
    m[4].metric("Max drawdown", _pct(row.max_dd_pct), "your account settings", delta_color="off")
    m[5].metric("Avg holding", f"{row.avg_bars:.0f} days")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Reached nR before the stop** (target ignored)")
        lv = []
        for r in p.get("r_levels", [1, 2, 3]):
            k = f"hit_{r}r_pct"
            if k in row and row[k] == row[k]:
                lo, hi = row[f"hit_{r}r_ci"]
                lv.append({"Level": f"{r}R", "Reached first": f"{row[k]:.0f}%", "95% range": f"{lo:.0f}–{hi:.0f}%"})
        st.dataframe(pd.DataFrame(lv), hide_index=True)
        st.markdown("**How trades ended**")
        st.dataframe(pd.DataFrame([row.exits]).T.rename(columns={0: "trades"}), width="stretch")
    with c2:
        st.markdown("**In-sample vs out-of-sample**")
        st.dataframe(pd.DataFrame([
            {"Period": "In-sample", "Trades": row.is_trades, "Win rate": _pct(row.is_win_rate),
             "Expectancy": f"{row.is_expectancy_r:+.2f}R" if row.is_expectancy_r == row.is_expectancy_r else "n/a"},
            {"Period": f"Out-of-sample (from {row.oos_from})", "Trades": row.oos_trades,
             "Win rate": _pct(row.oos_win_rate),
             "Expectancy": f"{row.oos_expectancy_r:+.2f}R" if row.oos_expectancy_r == row.oos_expectancy_r else "n/a"},
            {"Period": f"Walk-forward (test years from {row.wf_from})", "Trades": row.wf_trades,
             "Win rate": _pct(row.wf_win_rate),
             "Expectancy": f"{row.wf_expectancy_r:+.2f}R" if row.wf_expectancy_r == row.wf_expectancy_r else "n/a"},
            {"Period": f"Same years, fixed {p['stop_atr']}× ATR / {p['target_r']}R", "Trades": None,
             "Win rate": "",
             "Expectancy": _num(row.wf_fixed_expectancy_r) + "R"},
        ]), hide_index=True)
        st.caption("Out-of-sample and walk-forward cover different years, so they can disagree. Compare "
                   "walk-forward with the fixed-stop/target row: if both are similar, the difference comes "
                   "from which years were tested, not from re-picking the stop and target.")
        st.caption(f"Costs average {row.costs_per_trade_pct:.2f}% of position value per round trip "
                   f"({row.costs_per_trade_r:.2f}R).")

    curve, pf = portfolio_curve(tr, S)
    if not curve.empty:
        st.markdown(f"**Account replay**: ₹{S['profile']['capital']:,.0f} start, {pf['slots']} positions max, "
                    f"{pf['taken']} trades taken, {pf['skipped']} skipped because all slots were full."
                    + (f" **The capital was used up by {pf['ruined_on']}; no trades after that.**"
                       if pf.get("ruined_on") else ""))
        st.line_chart(curve.set_index("date")["equity"])
    yr = yearly(tr)
    if not yr.empty:
        st.markdown("**By year** (entry year)")
        st.bar_chart(yr.set_index("year")["total_r"])
        st.dataframe(yr.round(2), hide_index=True)
    wf_tab, _ = walk_forward(grid[grid["setup"] == sid] if not grid.empty else grid, bt["walk_forward"])
    if not wf_tab.empty:
        st.markdown("**Walk-forward**: stop/target chosen each year from the previous years only")
        st.dataframe(wf_tab.round(2), hide_index=True)
    with st.expander(f"All {len(tr)} trades"):
        show = tr.drop(columns=[c for c in ("run_id",) if c in tr]).sort_values("entry_date", ascending=False)
        st.dataframe(show, hide_index=True, width="stretch")
        st.download_button("Download trades CSV", show.to_csv(index=False), f"{sid}_trades.csv", "text/csv")


FUND_COLS = {
    "symbol": "Symbol", "company": "Company", "industry": "Industry", "price": "Price", "pe": "P/E",
    "sector_pe_median": "Sector P/E", "pb": "P/B", "roce_pct": "ROCE %", "roe_pct": "ROE %",
    "debt_to_equity": "Debt/Eq", "sales_cagr_3y": "Sales 3y %", "profit_cagr_3y": "Profit 3y %",
    "qtr_profit_yoy": "Qtr profit YoY %", "cfo_to_profit_3y": "CFO/Profit 3y", "promoter_pct": "Promoter %",
    "promoter_chg_4q": "Promoter Δ4q", "pledge_pct": "Pledged %", "n_red": "# Red", "n_green": "# Green",
}


def page_fundamentals(ov):
    st.header("Fundamental screen")
    fs = load_fundamentals_screen()
    if fs is None or fs.empty:
        st.info("No fundamentals yet. Run `python -m nse_research.cli fundamentals` (about 20 minutes for the "
                "Nifty 500 the first time; after that the daily job keeps them fresh).")
        return
    st.caption(f"{len(fs)} companies. Results are as reported (₹ crore), from Screener.in with Yahoo as a fallback; "
               "they change once a quarter and are usually 1-2 months old. Each flag is one threshold from "
               "settings.yaml and shows its numbers. There is no combined score. Banks/NBFCs/insurers skip the "
               "debt, ROCE and cash-flow flags and use ROE instead.")
    all_red = sorted({x for v in fs["red_flags"] for x in v})
    all_green = sorted({x for v in fs["green_flags"] for x in v})
    c1, c2, c3 = st.columns(3)
    max_red = c1.slider("Maximum red flags", 0, max(1, int(fs["n_red"].max())), 0)
    no_red = c2.multiselect("Must NOT have", all_red)
    need_green = c3.multiselect("Must have", all_green)
    inds = st.multiselect("Industry", sorted(fs["industry"].dropna().unique()))
    df = fs[fs["n_red"] <= max_red]
    if no_red:
        df = df[df["red_flags"].apply(lambda v: not set(no_red) & set(v))]
    if need_green:
        df = df[df["green_flags"].apply(lambda v: set(need_green) <= set(v))]
    if inds:
        df = df[df["industry"].isin(inds)]
    view = df.reindex(columns=list(FUND_COLS)).rename(columns=FUND_COLS)
    view["Red flags"] = df["red_flags"].apply(fmt_list)
    view["Green flags"] = df["green_flags"].apply(fmt_list)
    st.write(f"**{len(view)}** companies match.")
    st.dataframe(view, hide_index=True, width="stretch", height=480,
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in FUND_COLS.values()
                                if c not in ("Symbol", "Company", "Industry", "# Red", "# Green")})
    st.download_button("Download as CSV", view.to_csv(index=False), "fundamentals.csv", "text/csv")

    st.subheader("Company detail")
    pick = st.selectbox("Company", df["symbol"].tolist(), index=None, placeholder="Choose a company")
    if not pick:
        return
    r = df[df["symbol"] == pick].iloc[0]
    f = load_fund_detail(pick)
    st.caption(f"Source: {r['source']} ({r['basis']} accounts), fetched {r['fetched']}. "
               + (f"[Open on Screener](https://www.screener.in/company/{pick}/)" if r["source"] == "screener" else ""))
    show_fund_flags(pick)
    with st.expander("Every metric and how it is calculated"):
        rows = [
            ("Sales growth, 3y / 5y (% a year)", r["sales_cagr_3y"], r["sales_cagr_5y"], "CAGR of annual sales"),
            ("Profit growth, 3y / 5y (% a year)", r["profit_cagr_3y"], r["profit_cagr_5y"],
             "CAGR of annual net profit (blank if either end is a loss)"),
            ("Latest quarter vs a year ago: sales / profit (%)", r["qtr_sales_yoy"], r["qtr_profit_yoy"],
             f"quarter ending {r['latest_quarter']}"),
            ("ROCE % / ROE %", r["roce_pct"], r["roe_pct"],
             "ROCE = EBIT / (equity + borrowings); ROE = profit / average equity. " + str(r["metric_sources"])),
            ("Debt/equity / interest cover", r["debt_to_equity"], r["interest_cover"],
             "borrowings / (share capital + reserves); (PBT + interest) / interest, last 12 months"),
            ("Operating cash / profit, 3y / free cash flow 3y (₹ Cr)", r["cfo_to_profit_3y"], r["fcf_3y_cr"],
             "sum of 3 years' operating cash flow / sum of 3 years' net profit"),
            ("Debtor days now / 3 years ago", r["debtor_days"], r["debtor_days_3y_ago"], "receivables / sales × 365"),
            ("P/E / sector median", r["pe"], r["sector_pe_median"],
             f"price / last 4 quarters' EPS; median of {r['sector_peers']} profitable peers in {r['peer_group']}"),
            ("Promoter % / change over 4 quarters", r["promoter_pct"], r["promoter_chg_4q"],
             f"shareholding quarter {r['shareholding_quarter']}"),
            ("Pledged % of promoter shares", r["pledge_pct"], None, "NSE pledge disclosures"),
        ]
        st.dataframe(pd.DataFrame(rows, columns=["Metric", "Value", "Second value", "How"]).round(2),
                     hide_index=True, width="stretch")
    if f is not None:
        c1, c2 = st.columns(2)
        ann = pd.DataFrame({"Sales": f.series("annual", "sales"), "Net profit": f.series("annual", "net_profit")})
        if not ann.empty:
            fig = go.Figure([go.Bar(x=ann.index, y=ann[c], name=c) for c in ann])
            fig.update_layout(title="Annual (₹ Cr)", height=320, margin=dict(l=10, r=10, t=40, b=10))
            c1.plotly_chart(fig, width="stretch")
        q = pd.DataFrame({"Sales": f.series("quarterly", "sales"), "Net profit": f.series("quarterly", "net_profit")})
        if not q.empty:
            fig = go.Figure([go.Bar(x=q.index, y=q[c], name=c) for c in q])
            fig.update_layout(title="Quarterly (₹ Cr)", height=320, margin=dict(l=10, r=10, t=40, b=10))
            c2.plotly_chart(fig, width="stretch")
        sh = f.shareholding
        if not sh.empty:
            fig = go.Figure([go.Scatter(x=pd.to_datetime(g["quarter_end"]), y=g["pct"], name=cat, mode="lines+markers")
                             for cat, g in sh.groupby("category")])
            fig.update_layout(title="Shareholding (% of shares)", height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch")
    show_smart_money_for(pick)


def _r2(df: pd.DataFrame) -> pd.DataFrame:
    """Round number columns only (rounding a date column warns)."""
    return df.round({c: 2 for c in df.select_dtypes("number").columns})


def page_smart_money(ov):
    from nse_research.smartmoney.tracker import deal_summary, holder_changes, recent_deals, stake_changes
    st.header("Smart-money tracker")
    sm = load_smart_money()
    c = S["smart_money"]
    st.info("**This data is delayed.** Shareholding patterns are quarterly and companies file them up to 21 days "
            "after the quarter ends, so a stake change can be 3 to 15 weeks old when you see it. Bulk and block "
            "deals are published after market close. FII/DII flows are NSE's provisional figures for the day. "
            "A stake change says who bought, not what happens next.", icon="⏱️")
    if sm is None:
        return
    uni = load_overview()["scan"]
    names = dict(zip(uni["symbol"], uni["company"])) if not uni.empty else {}
    t1, t2, t3, t4 = st.tabs(["Stake changes", "Well-known investors", "Bulk & block deals", "FII / DII flows"])
    with t1:
        cats = st.multiselect("Holders", ["fii", "dii", "mf", "promoter"], default=["fii", "dii", "mf"],
                              format_func=lambda x: {"fii": "FIIs", "dii": "DIIs", "mf": "Mutual funds",
                                                     "promoter": "Promoters"}[x])
        mn = st.number_input("Smallest change (percentage points)", 0.0, 10.0, float(c["min_stake_change_pp"]), 0.25)
        ch = stake_changes(sm["shareholding"], mn, tuple(cats))
        way = st.radio("Direction", ["Increased", "Decreased", "Both"], horizontal=True)
        if way == "Increased":
            ch = ch[ch["change_pp"] > 0]
        elif way == "Decreased":
            ch = ch[ch["change_pp"] < 0].sort_values("change_pp")
        ch = ch.assign(company=ch["symbol"].map(names))
        st.write(f"**{len(ch)}** changes in each stock's latest filed quarter vs the one before.")
        st.dataframe(_r2(ch[["symbol", "company", "holder", "prev_pct", "pct", "change_pp", "quarter_end"]])
                     .rename(columns={"prev_pct": "Before %", "pct": "Now %", "change_pp": "Change (pts)",
                                      "quarter_end": "Quarter"}), hide_index=True, width="stretch")
    with t2:
        only = st.checkbox("Only names on my watch list (settings.yaml → smart_money.investors)", value=True)
        hc = holder_changes(sm["holders"], c["investors"], c["min_holder_change_pp"], only_known=only)
        hc = hc.assign(company=hc["symbol"].map(names))
        st.caption("Holders named in the shareholding filing (all promoters, and other holders above 1%). "
                   "A holder below 1% is not named, so 'exited / below 1%' can mean either.")
        st.dataframe(_r2(hc[["symbol", "company", "holder", "known_investor", "event", "prev_pct", "pct",
                             "change_pp", "quarter_end"]]), hide_index=True, width="stretch")
    with t3:
        days = st.slider("Last N days", 7, 365, int(c["deals_lookback_days"]))
        rd = recent_deals(sm["deals"], c["investors"], days)
        if rd.empty:
            st.write("No deals stored yet. They are collected by the daily job from NSE's end-of-day files.")
        else:
            st.markdown("**Net buying by deal clients, per stock**")
            st.dataframe(_r2(deal_summary(rd)), hide_index=True, width="stretch")
            st.markdown("**All deals**")
            st.dataframe(_r2(rd), hide_index=True, width="stretch", height=400)
    with t4:
        fl = sm["flows"]
        if fl.empty:
            st.write("No flows stored yet. NSE only publishes the latest day, so the history builds up from the "
                     "first daily run.")
        else:
            fl = fl.assign(date=pd.to_datetime(fl["date"]))
            fig = go.Figure([go.Bar(x=g["date"], y=g["net_cr"], name=cat) for cat, g in fl.groupby("category")])
            fig.update_layout(barmode="group", height=360, title="Net buying in the cash market (₹ Cr)",
                              margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, width="stretch")
            last20 = fl[fl["date"] >= fl["date"].max() - pd.Timedelta(days=30)].groupby("category")["net_cr"].sum()
            st.write("Last 30 days, net: " + ", ".join(f"{k} ₹{v:,.0f} Cr" for k, v in last20.items()))


# ------------------------------------------------------------------ Phase 4: sectors and plans
QUAD_ICON = {"Leading": "🟢", "Improving": "🔵", "Weakening": "🟠", "Lagging": "🔴"}


def page_sectors(ov):
    from nse_research.sectors.rotation import reasons, strongest_stocks
    st.header("Sector rotation")
    view = load_sectors()
    if view is None or view.table.empty:
        st.info("No sector data yet. It needs the Nifty 500 list (`init`) and price history.")
        return
    c = S["sectors"]
    n, k = c["rank_by"], c["momentum_days"]
    st.caption(
        f"As of {view.as_of:%d %b %Y}. Each sector is the equal-weighted average of its Nifty 500 stocks "
        f"(NSE's industry groups). **RS** = sector return minus {S['benchmark']['index_name']} return, in "
        f"percentage points. Sectors are ranked by RS over {n} days; nothing else goes into the rank. "
        f"**RS momentum** = RS today minus RS {k} days ago. **Leading**: ahead and gaining · **Improving**: "
        "behind but gaining · **Weakening**: ahead but losing ground · **Lagging**: behind and losing ground. "
        "**Breadth** = % of the sector's stocks above their 50 / 200 DMA.")
    t = view.table
    rising = t[t["rising"]]
    if len(rising):
        st.success("Rising sectors (Leading or Improving): " + ", ".join(
            f"{QUAD_ICON.get(q, '')} {s}" for s, q in zip(rising["sector"], rising["quadrant"])))
    w = c["return_windows"]
    tab = pd.DataFrame({
        "Rank": t["rank"], "Move": t["rank_change"], "Sector": t["sector"], "Stocks": t["stocks"],
        "Quadrant": [f"{QUAD_ICON.get(q, '')} {q}" for q in t["quadrant"]],
        **{f"Return {x}d %": t[f"ret_{x}"] for x in w},
        **{f"RS {x}d": t[f"rs_{x}"] for x in w},
        f"RS {n}d, {k}d ago": t["rs_rank_then"], "RS momentum": t["rs_momentum"],
        **{f"> {d} DMA %": t[f"breadth_{d}"] for d in c["breadth_dma"]},
        **{f"> {d} DMA % ({k}d ago)": t[f"breadth_{d}_then"] for d in c["breadth_dma"]},
    })
    num = {col: st.column_config.NumberColumn(format="%+.1f") for col in tab.columns
           if col.startswith(("RS", "Return"))}
    num.update({col: st.column_config.NumberColumn(format="%.0f") for col in tab.columns if "DMA" in col})
    num["Move"] = st.column_config.NumberColumn(format="%+d", help=f"Places gained in the rank vs {k} days ago")
    st.dataframe(tab, hide_index=True, width="stretch", column_config=num)

    fig = go.Figure()
    fig.add_hline(y=0, line_color="grey")
    fig.add_vline(x=0, line_color="grey")
    fig.add_trace(go.Scatter(x=t["rs_rank_now"], y=t["rs_momentum"], mode="markers+text", text=t["sector"],
                             textposition="top center", marker=dict(size=10 + t["stocks"] ** 0.5 * 2)))
    fig.update_layout(height=520, xaxis_title=f"RS {n}d (pts vs benchmark)", yaxis_title=f"RS momentum ({k}d change)",
                      margin=dict(l=10, r=10, t=30, b=10),
                      title="Right = ahead of the index · Up = gaining ground")
    st.plotly_chart(fig, width="stretch")

    pick = st.multiselect("RS through time", t["sector"].tolist(), default=t["sector"].head(3).tolist())
    if pick:
        rh = view.rs_hist[pick].dropna(how="all")
        f2 = go.Figure([go.Scatter(x=rh.index, y=rh[s], name=s) for s in pick])
        f2.add_hline(y=0, line_color="grey")
        f2.update_layout(height=360, yaxis_title=f"RS {n}d (pts)", margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(f2, width="stretch")

    st.subheader("Strongest stocks in each sector")
    st.caption(f"Ranked by RS over {n} days; only stocks above their {min(c['breadth_dma'])} DMA. "
               "Rising sectors first.")
    scan = ov["scan"]
    setups = scan.set_index("symbol")["setups_today"] if not scan.empty and "setups_today" in scan else pd.Series()
    order = pd.concat([rising, t[~t["rising"]]])
    for r in order.itertuples():
        with st.expander(f"{QUAD_ICON.get(r.quadrant, '')} {r.rank}. {r.sector} ({r.quadrant})", expanded=r.rising):
            for line in reasons(r._asdict(), c):
                st.markdown("- " + line)
            top = strongest_stocks(view, r.sector, c)
            if top.empty:
                st.write(f"No stock in this sector is above its {min(c['breadth_dma'])} DMA.")
                continue
            v = pd.DataFrame({
                "Symbol": top["symbol"], "Close": top["close"],
                **{f"RS {x}d": top[f"rs_{x}"] for x in w},
                "From 1y high %": top["from_high_pct"],
                "> 200 DMA": top.get(f"above_{max(c['breadth_dma'])}"),
                "Setups today": top["symbol"].map(lambda x: ", ".join(
                    SETUP_BY_ID[i].name for i in (setups.get(x) or []) if i in SETUP_BY_ID)),
            })
            st.dataframe(v, hide_index=True, width="stretch",
                         column_config={**{f"RS {x}d": st.column_config.NumberColumn(format="%+.1f") for x in w},
                                        "Close": st.column_config.NumberColumn(format="%.2f"),
                                        "From 1y high %": st.column_config.NumberColumn(format="%.1f")})

    st.subheader("Forward view for a sector")
    pick = st.selectbox("Sector", t["sector"].tolist(), index=None, placeholder="Choose a sector",
                        key="sector_scenario")
    if pick:
        from nse_research.scenarios.forward import trend_scenarios
        hist = load_sector_history(pick)
        if hist is None or hist.empty:
            st.info("No price history for this sector.")
        else:
            show_scenarios([trend_scenarios(hist, S["scenarios"], "sector")])
            st.caption("The sector index here is built from the sector's current members over 10 years, so it "
                       "leaves out stocks that have since left the sector or the index (survivorship bias).")


def _money(x):
    if x is None or x != x:
        return "n/a"
    return f"-₹{-x:,.0f}" if x < 0 else f"₹{x:,.0f}"


def show_scenarios(views, plan=None, key=""):
    """Bull / base / bear scenario views side by side, each with its arithmetic."""
    from nse_research.scenarios.forward import LABEL, vs_plan
    st.markdown(f"**Forward view** · _{LABEL}_")
    cols = st.columns(len(views))
    for col, v in zip(cols, views):
        with col:
            st.markdown(f"**{v.title}** · {v.horizon}")
            if not v.available:
                st.caption(" ".join(v.lines))
                continue
            t = pd.DataFrame([{"Case": c.name.capitalize(), "Return": f"{c.ret_pct:+.1f}%",
                               "Price": f"₹{c.price:,.2f}" if c.price else "n/a", "How": c.note} for c in v.cases])
            st.dataframe(t if t["How"].astype(bool).any() else t.drop(columns="How"), hide_index=True,
                         width="stretch")
            with st.expander("How this was worked out"):
                st.markdown("\n".join(f"- {x}" for x in v.lines))
            if plan is not None and v.kind == "trend":
                for line in vs_plan(v, plan):
                    st.caption(line)


def stock_scenarios(sym: str):
    from nse_research.scenarios.forward import stock_view
    px, _, _ = load_symbol(sym)
    if px is None or px.empty:
        return []
    close = px.sort_values("date").drop_duplicates("date", keep="last").set_index("date")["close"]
    close.index = pd.to_datetime(close.index)
    fs = load_fundamentals_screen()
    row = fs[fs["symbol"] == sym] if fs is not None and len(fs) else None
    fund = row.iloc[0].to_dict() if row is not None and len(row) else None
    return stock_view(close, fund, S["scenarios"])


def took_trade_form(p):
    """'I took this trade': record the fill so the app tracks P/L and sends exit alerts."""
    from nse_research.portfolio import trades as tj
    with st.expander(f"✅ I took this trade — record it on My trades"):
        with st.form(f"took_{p.symbol}"):
            st.caption("Enter what you actually got from your broker. The stop and targets are copied from the "
                       "plan; change them if you placed different ones.")
            c = st.columns(3)
            price = c[0].number_input("Price you got ₹", min_value=0.0, value=float(p.entry), step=0.05,
                                      format="%.2f")
            qty = c[1].number_input("Quantity", min_value=0, value=int(p.qty), step=1)
            d = c[2].date_input("Date", value=pd.Timestamp.today().date())
            c = st.columns(3)
            stop = c[0].number_input("Stop ₹", min_value=0.0, value=float(p.stop), step=0.05, format="%.2f")
            t1 = c[1].number_input("Target 1 ₹", min_value=0.0, value=float(p.t1.price), step=0.05, format="%.2f")
            t2 = c[2].number_input("Target 2 ₹", min_value=0.0, value=float(p.t2.price), step=0.05, format="%.2f")
            note = st.text_input("Note (optional)", key=f"tnote_{p.symbol}")
            if st.form_submit_button("Save trade"):
                try:
                    t = tj.open_trade(S, p.symbol, p.side, price, qty, d, stop or None, t1 or None, t2 or None,
                                      note, getattr(p, "day", None))
                    st.success(f"Saved: {'bought' if p.side == 'long' else 'sold short'} {t['qty']:,} "
                               f"{t['symbol']} at ₹{t['entry_price']:,.2f}. Track it on the My trades page; "
                               "you'll get an alert when it reaches the stop or a target.")
                except ValueError as err:
                    st.error(str(err))


def paper_only_banner(what="These plans are"):
    from nse_research.alerts.rules import plans_paper_only
    if plans_paper_only(S):
        st.error(f"**Paper only: don't trade {'these' if what.startswith('These') else 'this'} with real money.** "
                 f"{what} still made and tracked every day (Track record page), but the live plans were losing "
                 "money at the last review (21 Dec 2026) and no filter or learning model tested then fixed them. "
                 "Setting: settings.yaml → plan_status.paper_only.", icon="📝")


def show_plan(p):
    from nse_research.backtest.setups import SETUP_BY_ID as SB
    icon = {"BUY": "🟢", "SELL": "🔴", "AVOID": "⚪"}[p.signal]
    side = {"long": "long (cash delivery)", "short": "short (stock futures)"}.get(p.side, "")
    from nse_research.alerts.rules import plans_paper_only
    paper_tag = " · PAPER ONLY" if p.signal != "AVOID" and plans_paper_only(S) else ""
    st.markdown(f"### {icon} {p.signal} {p.symbol}" + (f" · {side}" if side else "") + paper_tag)
    if p.avoid:
        st.error("**Why AVOID**\n" + "\n".join(f"- {a}" for a in p.avoid))
    if p.reasons:
        st.markdown("**Why it is a candidate**\n" + "\n".join(f"- {a}" for a in p.reasons))
    if p.stop is None:
        return
    sgn = 1 if p.side == "long" else -1
    c = st.columns(4)
    c[0].metric("Entry zone", f"₹{p.entry_low:,.2f} – ₹{p.entry_high:,.2f}", help=(
        f"Last close ₹{p.entry:,.2f} ± {S['trade_plan']['entry_zone_atr']} ATR. Enter at the next open only if it "
        "opens inside the zone; the levels below assume an entry near the last close, so recompute them from your fill."))
    c[1].metric("Stop", f"₹{p.stop:,.2f}", f"{(p.stop / p.entry - 1) * 100:+.1f}%", delta_color="off")
    c[2].metric("Target 1", f"₹{p.t1.price:,.2f}", f"{p.t1.r:.1f}R · {(p.t1.price / p.entry - 1) * 100:+.1f}%",
                delta_color="off")
    c[3].metric("Target 2", f"₹{p.t2.price:,.2f}", f"{p.t2.r:.1f}R · {(p.t2.price / p.entry - 1) * 100:+.1f}%",
                delta_color="off")
    c = st.columns(4)
    c[0].metric("Quantity", f"{p.qty:,}", "capped at max position" if p.qty_capped else "from risk %",
                delta_color="off")
    c[1].metric("Position value", _money(p.position_value),
                f"{p.position_value / S['profile']['capital'] * 100:.1f}% of capital", delta_color="off")
    c[2].metric("₹ if stopped", _money(p.stop_level.pnl), f"{p.risk_pct_capital:.2f}% of capital at risk",
                delta_color="off")
    c[3].metric("₹ at T1 / T2", f"{_money(p.t1.pnl)} / {_money(p.t2.pnl)}", "after costs, before slippage",
                delta_color="off")
    risk = abs(p.entry - p.stop)
    st.markdown(
        f"- **Stop**: {p.stop_note}\n"
        + (f"- *Alternative*: {p.alt_stop_note}\n" if p.alt_stop_note else "")
        + f"- **Target 1** = {p.t1.note}: ₹{p.entry:,.2f} {'+' if sgn > 0 else '−'} {p.t1.r:.1f} × ₹{risk:,.2f} "
          f"risk per share. **Target 2** = {p.t2.note}.\n"
        + f"- **Size**: risk ₹{S.risk_amount:,.0f} ({S['profile']['risk_per_trade_pct']}% of capital) ÷ "
          f"₹{risk:,.2f} per share = {int(S.risk_amount // risk) if risk else 0:,} shares; "
          f"max position ₹{S.max_position_value:,.0f} ÷ ₹{p.entry:,.2f} = {int(S.max_position_value // p.entry):,}. "
          f"The smaller is used: **{p.qty:,}**.")
    if p.signal in ("BUY", "SELL"):
        took_trade_form(p)
        if st.button("👁 Watch this plan", key=f"watch_{p.symbol}",
                     help="Get an alert if it closes beyond the stop or target 1."):
            from nse_research.alerts import watchlist as wlm
            e = wlm.add(S, **wlm.plan_levels(p))
            st.success(f"Watching {p.symbol}: alert above ₹{e['above']:,.2f} or below ₹{e['below']:,.2f}. "
                       "See or change it on the Alerts page.")
    if p.history:
        st.info("**What happened before** (the backtest of this setup, not a forecast)\n"
                + "\n".join(f"- {h}" for h in p.history))
    if p.warnings:
        st.warning("**Check before acting**\n" + "\n".join(f"- {w}" for w in p.warnings))
    if p.setups:
        st.caption("Setups: " + ", ".join(SB[s].name for s in p.setups if s in SB)
                   + (f" · history from: {SB[p.ref_setup].name}" if p.ref_setup else ""))
    views = stock_scenarios(p.symbol)
    if views:
        show_scenarios(views, plan=p)


def page_plans(ov):
    from nse_research.plans.trade_plan import plans_table
    st.header("Trade plans")
    paper_only_banner()
    scan = ov["scan"]
    if scan.empty:
        st.info("No scan yet. Run `python -m nse_research.cli daily` (see README).")
        return
    p = S["profile"]
    st.caption(
        f"Candidates are stocks where a backtested setup fired on {ov['run_date']}. Long setups give BUY, short setups "
        "give SELL (stock futures, F&O stocks only), and any AVOID check that fires turns it to AVOID, with the reason. "
        f"Sizing uses capital ₹{p['capital']:,.0f}, risk {p['risk_per_trade_pct']}% per trade (₹{S.risk_amount:,.0f}) "
        f"and at most {p['max_position_pct']}% (₹{S.max_position_value:,.0f}) in one stock. Hit rates are what the "
        "setup did in the backtest, never a probability for this trade.")
    if "setups_today" not in scan:
        st.warning(f"The latest scan ({ov['run_date']}) was made before the backtested setups were added, so it "
                   "has no setups to plan from. Run `python -m nse_research.cli scan` and press Reload data.")
        return
    plans = load_plans(ov)
    if not plans:
        st.info("No backtested setup fired on the latest day.")
        return
    if load_bt_summary() is None:
        st.warning("No backtest stored, so plans have no history and can't be screened for setups that lost money. "
                   "Run `python -m nse_research.cli backtest`.")
    t = plans_table(plans)
    counts = t["signal"].value_counts()
    c = st.columns(3)
    for i, sig in enumerate(("BUY", "SELL", "AVOID")):
        c[i].metric(sig, int(counts.get(sig, 0)))
    show = st.multiselect("Show", ["BUY", "SELL", "AVOID"], default=["BUY", "SELL"])
    t = t[t["signal"].isin(show)]
    view = pd.DataFrame({
        "Symbol": t["symbol"], "Signal": t["signal"], "Setups": t["setups"], "Sector": t["sector"],
        "Sector trend": t["sector_quadrant"], "Entry from": t["entry_low"], "Entry to": t["entry_high"],
        "Stop": t["stop"], "T1": t["t1"], "T2": t["t2"], "R:R T1": t["rr1"], "R:R T2": t["rr2"], "Qty": t["qty"],
        "Value ₹": t["position_value"], "₹ at stop": t["pnl_stop"], "₹ at T1": t["pnl_t1"], "₹ at T2": t["pnl_t2"],
        "Why AVOID": t["avoid_reasons"], "# warnings": t["warnings"],
    })
    fmt = {col: st.column_config.NumberColumn(format="%.2f") for col in
           ("Entry from", "Entry to", "Stop", "T1", "T2")}
    fmt.update({col: st.column_config.NumberColumn(format="%.1f") for col in ("R:R T1", "R:R T2")})
    fmt.update({col: st.column_config.NumberColumn(format="localized") for col in
                ("Value ₹", "₹ at stop", "₹ at T1", "₹ at T2")})
    st.dataframe(view, hide_index=True, width="stretch", height=420, column_config=fmt)
    st.download_button("Download as CSV", view.to_csv(index=False), "trade_plans.csv", "text/csv")
    st.subheader("Plan detail")
    pick = st.selectbox("Stock", view["Symbol"].tolist(), index=None, placeholder="Choose a plan to see every number")
    if pick:
        show_plan(next(x for x in plans if x.symbol == pick))
        show_fund_flags(pick)
        show_smart_money_for(pick)


@st.cache_data(ttl=300)
def load_watch_closes():
    """Every symbol traded on the latest day, with its actual (unadjusted) close."""
    def f(s: Store):
        last = s.last_price_date()
        if last is None:
            return {}
        ser = S["universe"]["series"]
        ser = [ser] if isinstance(ser, str) else list(ser)
        df = s.q(f"SELECT symbol, max(close) AS close FROM prices WHERE date = ? AND series IN "
                 f"({','.join('?' * len(ser))}) GROUP BY symbol", [last, *ser])
        return dict(zip(df["symbol"], df["close"].astype(float)))
    return _with_store(f) or {}


def page_watchlist(ov):
    from nse_research.alerts import watchlist as wlm
    st.subheader("Your price alerts (watch list)")
    st.caption("Pick a stock and a price. After each evening's run you get an alert on the day the closing price "
               "crosses above or below your level. Prices are the actual closes you see on your broker. "
               "After a split or bonus, levels you set earlier are adjusted when they are checked.")
    closes = load_watch_closes()
    mine = wlm.load_file(S)
    if mine:
        t = pd.DataFrame(mine)
        t["last close"] = [closes.get(x) for x in t["symbol"]]
        def gap(lvl, c):
            return (lvl / c - 1) * 100 if lvl is not None and lvl == lvl and c else None
        for k in ("above", "below"):
            if k not in t:
                t[k] = None
            t[f"gap to {k} %"] = [gap(lv, c) for lv, c in zip(t[k], t["last close"])]
        cols = [c for c in ("symbol", "last close", "above", "gap to above %", "below", "gap to below %",
                            "note", "added") if c in t]
        st.dataframe(t[cols], hide_index=True, width="stretch", column_config={
            c: st.column_config.NumberColumn(format="%.2f") for c in
            ("last close", "above", "below", "gap to above %", "gap to below %")})
        drop = st.multiselect("Remove", [x["symbol"] for x in mine], placeholder="Choose stocks to stop watching")
        if drop and st.button(f"Remove {len(drop)}"):
            wlm.remove(S, drop)
            st.success("Removed: " + ", ".join(drop))
            st.rerun()
    else:
        st.write("You aren't watching any stocks yet. Add one below, or press **Watch this plan** on any "
                 "BUY / SELL trade plan to watch its stop and target 1.")
    with st.form("add_watch", clear_on_submit=True):
        c = st.columns([2, 1, 1, 2])
        syms = sorted(closes) or []
        sym = c[0].selectbox("Stock", syms, index=None, placeholder="Type to search") if syms else \
            c[0].text_input("Stock symbol (NSE)", placeholder="e.g. RELIANCE")
        above = c[1].number_input("Alert if it closes above ₹", min_value=0.0, value=0.0, step=1.0,
                                  help="Leave at 0 for no 'above' alert.")
        below = c[2].number_input("Alert if it closes below ₹", min_value=0.0, value=0.0, step=1.0,
                                  help="Leave at 0 for no 'below' alert.")
        note = c[3].text_input("Note (optional)", placeholder="e.g. breakout above resistance")
        if st.form_submit_button("Add to watch list"):
            try:
                e = wlm.add(S, sym or "", above or None, below or None, note)
                last = closes.get(e["symbol"])
                if closes and e["symbol"] not in closes:
                    st.warning(f"{e['symbol']} has no price on the latest day, so check the NSE symbol.")
                st.success(f"Watching {e['symbol']}" + (f" (last close ₹{last:,.2f})" if last else "")
                           + ". Adding the same stock again replaces its levels.")
                st.rerun()
            except ValueError as err:
                st.error(str(err))
    other = wlm.from_settings(S)
    if other:
        st.caption("Also watched, from settings files (edit those files to change): "
                   + ", ".join(f"{x['symbol']}" for x in other))
    st.caption(f"Saved in {wlm.path(S)}.")


def _split_adjusted(trades: list[dict]) -> list[dict]:
    from nse_research.portfolio import trades as tj
    return (_with_store(lambda s: tj.adjusted(trades, s, S["universe"]["series"])) or trades) if trades else []


def page_trades(_ov):
    from nse_research.portfolio import trades as tj
    st.header("My trades")
    st.caption("Trades you took, with profit or loss after brokerage and taxes. Open trades are valued at the "
               "latest closing price (end-of-day data, not live). After each evening run you get an alert when "
               "a trade reaches its stop or a target, when the app's signal turns the other way, or when it has "
               f"been held {S['profile'].get('holding_days_max', 180)} days.")
    book = tj.load(S)
    last = load_watch_closes()
    shown = _split_adjusted(book)
    tab = tj.table(shown, last, S["costs"])
    sm = tj.summary(tab)
    c = st.columns(4)
    c[0].metric("Open trades", sm["open"], f"{_money(sm['invested'])} invested", delta_color="off")
    c[1].metric("Open P/L (unrealised)", _money(sm["unrealised"]),
                f"{sm['unrealised'] / S['profile']['capital'] * 100:+.2f}% of capital", delta_color="off")
    c[2].metric("Closed P/L (realised)", _money(sm["realised"]),
                f"{sm['realised'] / S['profile']['capital'] * 100:+.2f}% of capital", delta_color="off")
    c[3].metric("Closed trades won", f"{sm['wins']} of {sm['closed']}",
                f"{sm['win_rate']:.0f}% win rate" if sm["win_rate"] is not None else "none closed yet",
                delta_color="off")
    money = st.column_config.NumberColumn(format="localized")
    px = st.column_config.NumberColumn(format="%.2f")
    cfg = {"Entry ₹": px, "Now ₹": px, "Exit ₹": px, "Stop ₹": px, "T1 ₹": px, "T2 ₹": px,
           "Invested ₹": money, "P/L ₹": money, "Move %": st.column_config.NumberColumn(format="%+.1f"),
           "R": st.column_config.NumberColumn(format="%+.2f", help="P/L divided by what you risked to the stop.")}
    names = {"symbol": "Stock", "side": "Side", "entry_date": "Entry date", "entry_price": "Entry ₹", "qty": "Qty",
             "invested": "Invested ₹", "price": "Now ₹", "stop": "Stop ₹", "t1": "T1 ₹", "t2": "T2 ₹",
             "move_pct": "Move %", "pnl": "P/L ₹", "r": "R", "days": "Days", "exit_date": "Exit date",
             "exit_reason": "Why closed", "note": "Note"}

    for t in shown:
        if t.get("splits"):
            st.info(tj.split_note(t))

    st.subheader("Open trades")
    o = tab[tab["status"] == "open"] if not tab.empty else tab
    if o.empty:
        st.write("No open trades. On the Trade plans page, open a BUY or SELL plan and use "
                 "**I took this trade**, or add one by hand below.")
    else:
        cols = ["symbol", "side", "entry_date", "entry_price", "qty", "price", "move_pct", "pnl", "r", "stop", "t1",
                "t2", "days", "note"]
        st.dataframe(o[cols].rename(columns=names), hide_index=True, width="stretch", column_config=cfg)
        with st.form("close_trade"):
            st.markdown("**Close a trade** (after you sell, or buy back a short, with your broker)")
            ids = o["id"].tolist()
            c = st.columns([2, 1, 1, 2])
            pick = c[0].selectbox("Trade", ids, format_func=lambda i: f"{i} ({o.set_index('id').at[i, 'side']})")
            nowp = o.set_index("id").at[pick, "price"] if pick else None
            xp = c[1].number_input("Exit price ₹", min_value=0.0, value=float(nowp or 0.0), step=0.05,
                                   format="%.2f")
            xd = c[2].date_input("Exit date", value=pd.Timestamp.today().date())
            why = c[3].selectbox("Why", tj.EXIT_REASONS, index=len(tj.EXIT_REASONS) - 1)
            if st.form_submit_button("Close trade"):
                try:
                    t = tj.close_trade(S, pick, xp, xd, why)
                    pnl = tj.table(_split_adjusted([t]), {}, S["costs"])["pnl"].iloc[0]
                    st.success(f"Closed {t['symbol']}: {_money(pnl)} after costs.")
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))

    st.subheader("Closed trades")
    cl = tab[tab["status"] == "closed"] if not tab.empty else tab
    if cl.empty:
        st.write("None yet.")
    else:
        cols = ["symbol", "side", "entry_date", "entry_price", "exit_date", "price", "qty", "pnl", "r", "days",
                "exit_reason", "note"]
        st.dataframe(cl[cols].rename(columns={**names, "price": "Exit ₹"}).sort_values("Exit date", ascending=False),
                     hide_index=True, width="stretch", column_config=cfg)
        st.download_button("Download all trades as CSV", tab.to_csv(index=False), "my_trades.csv", "text/csv")

    with st.expander("Add a trade by hand (one that isn't on a trade plan)"):
        with st.form("manual_trade", clear_on_submit=True):
            c = st.columns(4)
            syms = sorted(last)
            sym = c[0].selectbox("Stock", syms, index=None, placeholder="Type to search") if syms else \
                c[0].text_input("Stock symbol (NSE)")
            side = c[1].selectbox("Side", ["long", "short"], format_func=lambda x: {"long": "Bought (long)",
                                                                                  "short": "Sold short"}[x])
            price = c[2].number_input("Price ₹", min_value=0.0, step=0.05, format="%.2f")
            qty = c[3].number_input("Quantity", min_value=0, step=1)
            c = st.columns(4)
            d = c[0].date_input("Date", value=pd.Timestamp.today().date())
            stop = c[1].number_input("Stop ₹ (optional)", min_value=0.0, step=0.05, format="%.2f")
            t1 = c[2].number_input("Target 1 ₹ (optional)", min_value=0.0, step=0.05, format="%.2f")
            t2 = c[3].number_input("Target 2 ₹ (optional)", min_value=0.0, step=0.05, format="%.2f")
            note = st.text_input("Note (optional)")
            if st.form_submit_button("Save trade"):
                try:
                    t = tj.open_trade(S, sym or "", side, price, qty, d, stop or None, t1 or None, t2 or None, note)
                    st.success(f"Saved {t['id']}.")
                    st.rerun()
                except ValueError as err:
                    st.error(str(err))

    if book:
        with st.expander("Delete a trade entered by mistake"):
            gone = st.selectbox("Trade", [t["id"] for t in book], index=None, key="del_trade")
            if gone and st.button(f"Delete {gone}", type="secondary"):
                tj.delete_trade(S, gone)
                st.rerun()
    st.caption(f"Saved in {tj.path(S)}. {DISCLAIMER}")


@st.cache_data(ttl=300)
def load_track():
    from nse_research.plans import track
    return _with_store(lambda s: track.load(s, S))


def page_track(_ov):
    from nse_research.plans import track
    st.header("Track record")
    paper_only_banner()
    mr = int(S["backtest"].get("min_trades_reliable", 30))
    st.caption(
        "How the app's own BUY and SELL plans actually did, followed forward on real prices. The rules are fixed in "
        "advance and the same for every plan: you're in at the next day's open, but only if it opens inside the "
        "entry zone (otherwise the plan is *not filled*, as the plan tells you to skip it). You're out at the stop, "
        f"at target 1, or at the close after {S['backtest']['max_hold_days']} trading days, whichever comes first; "
        "if the stop and target are both touched on one day, the stop is assumed. P/L uses the plan's quantity "
        "after brokerage and taxes, before slippage. Your own trades are on the My trades page; this page is the "
        "app's record, whether or not you took the plans.")
    tr = load_track()
    if tr is None:
        return
    sm = track.summary(tr, mr)
    if sm["low_confidence"]:
        st.warning(f"**Low confidence**: {sm['closed']} finished plan(s), fewer than {mr}. With so few, the numbers "
                   "below can easily be luck, good or bad. Judge the app on this page only once it has "
                   f"{mr}+ finished plans.", icon="⚠️")
    c = st.columns(5)
    c[0].metric("Plans followed", sm["plans"], f"{sm['closed']} finished, {sm['open']} running", delta_color="off")
    if sm["closed"]:
        c[1].metric("Made money", f"{sm['win_rate']:.0f}%", help="Share of finished plans with a profit.")
        c[2].metric("Average R", f"{sm['avg_r']:+.2f}R",
                    help="Average result in units of the risk to the stop. +1R = made what it risked; -1R = hit "
                         "the stop. Above 0 means the plans make money on average.")
        c[3].metric("Total P/L", _money(sm["total_pnl"]), "after costs", delta_color="off")
        if sm.get("avg_nifty_pct") is not None:
            c[4].metric("Average move vs Nifty 500", f"{sm['avg_move_pct']:+.1f}%",
                        f"{sm['avg_move_pct'] - sm['avg_nifty_pct']:+.1f} pts vs {sm['avg_nifty_pct']:+.1f}%",
                        help=f"Beat the index over the same days in {sm['beat_nifty_pct']:.0f}% of finished plans.")
        bo = sm.get("by_outcome") or {}
        st.caption("How they finished: " + ", ".join(f"{k} {v}" for k, v in
                                                   (("target", bo.get("target", 0)), ("stop", bo.get("stop", 0)),
                                                    ("time limit", bo.get("time", 0)))) +
                   f". Not filled (opened outside the zone): {sm['not_filled']}.")
    else:
        st.info(track.summary_text(sm))
    names = {"plan_day": "Plan day", "symbol": "Stock", "signal": "Signal", "outcome": "How it ended",
             "entry_date": "Entry day", "entry": "Entry ₹", "stop": "Stop ₹", "t1": "T1 ₹", "exit_date": "Exit day",
             "exit": "Exit ₹", "days": "Days", "qty": "Qty", "move_pct": "Move %", "r": "R", "pnl": "P/L ₹",
             "nifty_pct": "Nifty 500 %", "vs_nifty_pp": "vs Nifty (pts)", "setups": "Setups", "note": "Note",
             "zone_low": "Zone from ₹", "zone_high": "Zone to ₹"}
    px = st.column_config.NumberColumn(format="%.2f")
    pct = st.column_config.NumberColumn(format="%+.1f")
    cfg = {"Entry ₹": px, "Stop ₹": px, "T1 ₹": px, "Exit ₹": px, "Zone from ₹": px, "Zone to ₹": px,
           "Move %": pct, "Nifty 500 %": pct, "vs Nifty (pts)": pct,
           "R": st.column_config.NumberColumn(format="%+.2f"), "P/L ₹": st.column_config.NumberColumn(format="localized")}

    def show(df, cols):
        d = df[cols].copy()
        for k in ("plan_day", "entry_date", "exit_date"):
            if k in d:
                d[k] = pd.to_datetime(d[k]).dt.date
        st.dataframe(d.rename(columns=names), hide_index=True, width="stretch", column_config=cfg)

    for title, stat, cols, empty in (
        ("Finished plans", "closed", ["plan_day", "symbol", "signal", "outcome", "entry_date", "entry", "stop", "t1",
                                      "exit_date", "exit", "days", "move_pct", "r", "pnl", "nifty_pct", "vs_nifty_pp",
                                      "setups"], "None yet."),
        ("Still running (valued at the latest close, not in the totals)", "open",
         ["plan_day", "symbol", "signal", "entry_date", "entry", "stop", "t1", "exit_date", "exit", "days",
          "move_pct", "r", "pnl", "nifty_pct", "vs_nifty_pp", "setups"], "None."),
        ("Not filled (opened outside the entry zone)", "not filled",
         ["plan_day", "symbol", "signal", "zone_low", "zone_high", "note", "setups"], "None."),
    ):
        st.subheader(title)
        part = tr[tr["status"] == stat] if len(tr) else tr
        if part.empty:
            st.write(empty)
        else:
            show(part, cols)
    wait = int((tr["status"] == "waiting").sum()) if len(tr) else 0
    if wait:
        st.caption(f"{wait} plan(s) from the latest day are waiting for the next trading day's open.")
    if len(tr):
        st.download_button("Download as CSV", tr.to_csv(index=False), "track_record.csv", "text/csv")
    st.caption(DISCLAIMER)

@st.cache_data(ttl=300)
def load_bench_df():
    return _with_store(lambda s: s.index_prices(S["benchmark"]["index_name"]))


def page_scorecard(_ov):
    from nse_research import scorecard as scm
    from nse_research.momentum import paper, strategy as ms
    from nse_research.portfolio import trades as tj
    st.header("Monthly scorecard")
    st.caption(
        "Three ways of trading side by side, month by month, each against the Nifty 500: **your real trades** "
        "(My trades page), **the app's plans followed forward** (Track record page) and the **momentum paper "
        "portfolio** (Momentum page). Trades and plans count in the month they closed, after brokerage and taxes; "
        "momentum counts the change in the paper portfolio's value, open positions included. *% of capital* is "
        "the ₹ P/L ÷ your capital, the fair comparison with the index's % change. Settings: settings.yaml → scorecard.")
    tab = tj.table(_split_adjusted(tj.load(S)), load_watch_closes(), S["costs"])
    tr = load_track()
    bench = load_bench_df()
    mom = None
    state = paper.load(S)
    if state:
        today = pd.Timestamp.today().normalize()
        since = min(pd.Timestamp(state["start_after"]) - pd.Timedelta(days=40), today - pd.Timedelta(days=75))
        got = load_momentum(str(since.date()))       # the same cached panel as the Momentum page
        mom = {"equity": pd.Series(dtype=float)}
        if got is not None and not got[0].C.empty:
            first = paper.first_rebalance(got[0], state["start_after"])
            if first is not None:
                pr = ms.params(S)
                mom = ms.simulate(got[0], got[1], pr, S["costs"], first)
                mom["capital"] = pr["capital"]
    sc = scm.build(S, tab, tr, mom, bench)
    sc["months_shown"] = scm.params(S)["months"]
    T, mr, mm = sc["totals"], sc["min_trades_reliable"], sc["min_months_reliable"]

    low = [f"{scm.SOURCES[k]} ({T[k]['closed']} closed, needs {mr})" for k in ("mine", "plans")
           if T[k]["low_confidence"]]
    if T["momentum"].get("started") and T["momentum"]["low_confidence"]:
        low.append(f"{scm.SOURCES['momentum']} ({T['momentum']['months']} month(s), needs {mm})")
    if low:
        st.warning("**Low confidence**: " + "; ".join(low) + ". With so little history the numbers below can "
                   "easily be luck, good or bad. Don't switch approach on them yet.", icon="⚠️")

    st.subheader("Since the start")
    c = st.columns(3)
    for col, k in zip(c, ("mine", "plans")):
        t = T[k]
        if t["closed"]:
            col.metric(scm.SOURCES[k], _money(t["pnl"]), f"{t['pct_capital']:+.2f}% of capital", delta_color="normal")
            extra = f"{t['closed']} closed, {t['win_rate']:.0f}% made money, average {t['avg_r']:+.2f}R"
            if t.get("nifty_span_pct") is not None:
                extra += f". Nifty 500 over the same span: {t['nifty_span_pct']:+.1f}%"
            col.caption(extra + f". {t.get('open', 0)} still open.")
        else:
            col.metric(scm.SOURCES[k], "none closed yet")
            col.caption(f"{t.get('open', 0)} still open.")
    t = T["momentum"]
    if not t.get("started"):
        c[2].metric(scm.SOURCES["momentum"], "not started")
        c[2].caption("Start it on the Momentum page.")
    elif not t["months"]:
        c[2].metric(scm.SOURCES["momentum"], "waiting")
        c[2].caption("The portfolio forms at the next month-end close.")
    else:
        c[2].metric(scm.SOURCES["momentum"], _money(t["pnl"]), f"{t['pct_capital']:+.2f}%", delta_color="normal")
        c[2].caption(f"Since {t['start']:%d %b %Y}. Nifty 500 over the same days: "
                     f"{(t.get('nifty_span_pct') or 0):+.1f}%. Worst fall so far {t.get('max_dd_pct') or 0:.1f}%.")

    df = sc["months"]
    if df.empty:
        st.info("Nothing to score yet: no trade or plan has closed and the momentum paper portfolio hasn't formed. "
                "The table fills in as they do.")
        st.caption(DISCLAIMER)
        return
    st.subheader("Month by month")
    show = df.head(sc["months_shown"])
    d = pd.DataFrame({"Month": [f"{m:%b %Y}" for m in show.index], "Nifty 500 %": show["nifty_pct"].to_numpy()})
    for k in ("mine", "plans"):
        n = scm.SOURCES[k]
        d[f"{n}: closed"] = show[f"{k}_n"].to_numpy()
        d[f"{n}: P/L ₹"] = show[f"{k}_pnl"].round(0).to_numpy()
        d[f"{n}: % of capital"] = show[f"{k}_pct_capital"].to_numpy()
        d[f"{n}: avg R"] = show[f"{k}_avg_r"].to_numpy()
    n = scm.SOURCES["momentum"]
    d[f"{n}: P/L ₹"] = show["momentum_pnl"].round(0).to_numpy()
    d[f"{n}: % of capital"] = show["momentum_pct_capital"].to_numpy()
    pct = st.column_config.NumberColumn(format="%+.2f")
    cfg = {c: pct for c in d if c.endswith("%") or c.endswith("% of capital")}
    cfg.update({c: st.column_config.NumberColumn(format="localized") for c in d if c.endswith("P/L ₹")})
    cfg.update({c: st.column_config.NumberColumn(format="%+.2f") for c in d if c.endswith("avg R")})
    st.dataframe(d, hide_index=True, width="stretch", column_config=cfg)

    fig = go.Figure()
    xs = [f"{m:%b %Y}" for m in show.index[::-1]]
    fig.add_bar(x=xs, y=show["nifty_pct"][::-1], name="Nifty 500 %")
    for k in ("mine", "plans", "momentum"):
        y = show[f"{k}_pct_capital"][::-1]
        if y.notna().any():
            fig.add_bar(x=xs, y=y, name=f"{scm.SOURCES[k]} (% of capital)")
    fig.update_layout(barmode="group", height=340, margin={"l": 10, "r": 10, "t": 30, "b": 10}, yaxis_title="%",
                      legend={"orientation": "h", "y": -0.2})
    st.plotly_chart(fig, width="stretch")

    month = st.selectbox("Read a month in words", list(show.index), format_func=lambda m: f"{m:%B %Y}")
    for line in scm.month_lines(sc, month):
        st.markdown(f"- {line}")
    st.download_button("Download this month's scorecard (Markdown)", scm.markdown(sc, month),
                       f"scorecard-{month:%Y-%m}.md", "text/markdown")
    st.caption("The evening run also saves last month's scorecard to data/reports/scorecard-YYYY-MM.md on its "
               "first run after each month ends. " + DISCLAIMER)


@st.cache_resource(ttl=600, show_spinner="Ranking stocks by 12-month return…")
def load_momentum(since: str | None):
    from nse_research.momentum import strategy as ms
    return _with_store(lambda s: (ms.load_panel(s, S, since), ms.load_bench(s, S)))


def _mom_table(df, cols, names, key):
    pct = st.column_config.NumberColumn(format="%+.1f")
    cfg = {"Close ₹": st.column_config.NumberColumn(format="%.2f"), "12-1 return %": pct, "Above 200 DMA %": pct,
           "From 52w high %": pct, "Value ₹": st.column_config.NumberColumn(format="localized"),
           "Entry ₹": st.column_config.NumberColumn(format="%.2f"), "Now ₹": st.column_config.NumberColumn(format="%.2f"),
           "Exit ₹": st.column_config.NumberColumn(format="%.2f"), "P/L ₹": st.column_config.NumberColumn(format="localized"),
           "Return %": pct}
    d = df[[c for c in cols if c in df]].copy()
    for k in ("value", "pnl"):
        if k in d:
            d[k] = d[k].round(0)
    for k in ("entry_date", "exit_date"):
        if k in d:
            d[k] = pd.to_datetime(d[k]).dt.date
    st.dataframe(d.rename(columns=names), hide_index=True, width="stretch", column_config=cfg, key=key)


def _mom_curve(res, title, label="Momentum (paper)"):
    fig = go.Figure()
    fig.add_scatter(x=res["equity"].index, y=res["equity"], name=label, line={"width": 2})
    if res.get("bench") is not None:
        fig.add_scatter(x=res["bench"].index, y=res["bench"], name=f"{S['benchmark']['index_name']} (same ₹)",
                        line={"width": 1.5, "dash": "dot"})
    fig.update_layout(title=title, height=360, margin={"l": 10, "r": 10, "t": 40, "b": 10},
                      yaxis_title="₹", legend={"orientation": "h", "y": -0.15})
    st.plotly_chart(fig, width="stretch")


def page_momentum(_ov):
    from nse_research.momentum import paper, strategy as ms
    pr = ms.params(S)
    R = ms.RESEARCH
    st.header("Momentum: monthly top 10")
    st.caption(
        f"At each month-end, hold the {pr['top_n']} strongest stocks by 12-month return ignoring the latest month "
        f"(12-1 momentum), {_money(pr['slot_value'])} each ({pr['slot_pct']:.0f}% of {_money(pr['capital'])}), "
        f"bought at the next day's open and held until the next month-end. No stop. Only stocks in the top "
        f"{pr['universe_top_n']} by turnover that day, closing above their {pr['trend_dma']} DMA, qualify. "
        "This is separate from the daily trade plans. Settings: settings.yaml → momentum.")
    st.error(
        f"**Expect deep falls.** In testing this rule fell up to **{R['is_dd']:.0f}%** from its peak before Nov "
        f"2023 and **{R['oos_dd']:.0f}%** after, against {R['n500_is_dd']:.0f}% and {R['n500_oos_dd']:.0f}% for the "
        f"Nifty 500. On {_money(pr['capital'])}, a 35% fall is about {_money(pr['capital'] * 0.35)} down, often over "
        "several months in a row. It "
        f"made +{R['oos_ret']:.1f}%/yr after Nov 2023 vs +{R['n500_oos_ret']:.1f}%/yr for the Nifty 500 "
        f"(+{R['is_ret']:.1f}% vs +{R['n500_is_ret']:.1f}% before), but past results can fail to repeat, and "
        "2020–21 flatters the earlier figure. **Paper-trade it first** and only use money you could leave through "
        "a 40% fall without selling.", icon="⚠️")
    state = paper.load(S)
    today = pd.Timestamp.today().normalize()
    since = min(pd.Timestamp(state["start_after"]) - pd.Timedelta(days=40), today - pd.Timedelta(days=75)) \
        if state else today - pd.Timedelta(days=75)
    got = load_momentum(str(since.date()))
    if got is None:
        return
    panel, bench = got
    if panel.C.empty:
        st.info("Not enough stored price history to rank stocks. Run the backfill first (see README).")
        return

    # ---- paper portfolio (needed first: this month's actions are versus your paper holdings)
    res, first = None, None
    if state:
        first = paper.first_rebalance(panel, state["start_after"])
        if first is not None:
            res = ms.simulate(panel, bench, pr, S["costs"], first)
    holdings_before = None
    v0 = ms.current(panel, pr)
    if res is not None and v0.get("as_of") is not None:
        # paper holdings just before the latest month-end's trades
        log = [e for e in res["log"] if e["signal_day"] == v0["as_of"]]
        if log:
            holdings_before = [s for s in log[0]["keep"] + log[0]["sell"]]
        elif res["pending"] is not None and res["pending"]["day"] == v0["as_of"]:
            holdings_before = res["next_holdings"]
    v = ms.current(panel, pr, holdings_before) if holdings_before is not None else v0
    if v.get("as_of") is None:
        st.info("No completed month in the stored data yet.")
        return

    st.subheader(f"The list from the {v['as_of']:%d %b %Y} close")
    when = (f"Trade at the open on {v['trade_day']:%a %d %b}." if v.get("trade_day") is not None else
            "These were the trades at the next open after that close.")
    st.markdown(f"{when} Next rebalance: after the close on about **{v['next_rebalance']:%a %d %b %Y}** "
                "(the month's last trading day), trading at the next open. Compared with " + v["vs"] + ".")
    c = st.columns(3)
    c[0].metric("Buy", len(v["buy"]))
    c[1].metric("Keep", len(v["keep"]))
    c[2].metric("Sell", len(v["sells"]))
    names = {"rank": "Rank", "action": "Action", "symbol": "Stock", "company": "Company", "sector": "Sector",
             "mom_pct": "12-1 return %", "close": "Close ₹", "above_dma_pct": "Above 200 DMA %",
             "from_high_pct": "From 52w high %", "qty": "Qty", "value": "Value ₹", "why": "Why it goes",
             "entry_date": "Bought", "entry": "Entry ₹", "price": "Now ₹", "pnl": "P/L ₹", "ret_pct": "Return %",
             "exit_date": "Sold", "exit": "Exit ₹"}
    _mom_table(v["table"], ["rank", "action", "symbol", "company", "sector", "mom_pct", "close", "above_dma_pct",
                            "from_high_pct", "qty", "value"], names, "mom_list")
    st.caption(f"Qty = {_money(pr['slot_value'])} ÷ that close, a guide only: buy with the slot amount at the "
               "open. Prices are split-adjusted closes.")
    if len(v["sells"]):
        st.markdown("**Sell**")
        _mom_table(v["sells"], ["symbol", "company", "why"], names, "mom_sells")
    sec = v["table"]["sector"][v["table"]["sector"] != "—"].value_counts()
    if len(sec) and sec.iat[0] >= max(3, pr["top_n"] * 0.4):
        st.warning(f"{sec.iat[0]} of the {len(v['table'])} stocks are in {sec.index[0]}: momentum often bunches "
                   "into one sector, so one bad sector month hits the whole list.")
    p = v.get("provisional")
    if p:
        with st.expander(f"If the month ended today ({p['as_of']:%d %b}): who would come in and go out"):
            st.write(f"Would buy: {', '.join(p['buy']) or 'none'}. Would sell: {', '.join(p['sell']) or 'none'}. "
                     "Provisional only: nothing changes until the month-end close.")
            _mom_table(p["ranked"].head(pr["top_n"] * 2), ["rank", "symbol", "company", "sector", "mom_pct", "close",
                                                          "above_dma_pct", "from_high_pct"], names, "mom_prov")
    with st.expander(f"Full ranking on {v['as_of']:%d %b} ({len(v['ranked'])} stocks qualified)"):
        _mom_table(v["ranked"], ["rank", "symbol", "company", "sector", "mom_pct", "close", "above_dma_pct",
                                 "from_high_pct"], names, "mom_all")

    # ---- paper trading
    st.subheader("Paper trading")
    if not state:
        st.write("Follow the rule on paper with real prices, without risking money. The paper portfolio is formed "
                 "at the next month-end close and bought at the next open, so every result is a true forward test. "
                 "Each month it does exactly what the list says.")
        if st.button("Start paper trading", type="primary"):
            paper.start(S, panel.dates[-1])
            st.cache_resource.clear()
            st.rerun()
    elif res is None:
        st.info(f"Paper trading started {pd.Timestamp(state['created']):%d %b %Y}. The first paper portfolio is "
                f"formed at the close on about {ms.next_month_end(panel.dates[-1]):%d %b %Y} and bought at the next "
                "open; results appear here after that.")
    else:
        bn = S["benchmark"]["index_name"]
        first_trade = res["log"][0]["trade_day"] if res["log"] else None
        if first_trade is None:
            st.info(f"Paper portfolio formed at the {first:%d %b %Y} close; it is bought at the next open. "
                    f"Planned buys: {', '.join(res['pending']['target'])}.")
        else:
            if res["dd_now_pct"] >= pr["drawdown_warn_pct"]:
                st.error(f"The paper portfolio is **{res['dd_now_pct']:.1f}% below its peak**, past the "
                         f"{pr['drawdown_warn_pct']:.0f}% warning level. In testing, falls like this happened and "
                         "recovered, but not always quickly. This is what real money would have felt like.", icon="🔻")
            c = st.columns(4)
            pnl = res["equity"].iat[-1] - pr["capital"]
            c[0].metric("Paper P/L", _money(pnl), f"{res['ret_pct']:+.1f}% of capital", delta_color="off")
            if res.get("bench_ret_pct") is not None:
                c[1].metric(f"{bn}, same days", f"{res['bench_ret_pct']:+.1f}%",
                            f"{res['ret_pct'] - res['bench_ret_pct']:+.1f} pts vs the index", delta_color="off")
            c[2].metric("Below peak now", f"{res['dd_now_pct']:.1f}%")
            c[3].metric("Worst fall so far", f"{res['max_dd_pct']:.1f}%",
                        f"index: {res['bench_max_dd_pct']:.1f}%" if res.get("bench_max_dd_pct") is not None else None,
                        delta_color="off")
            st.caption(f"Since the open on {first_trade:%d %b %Y}. Value after brokerage, taxes and "
                       f"{S['backtest']['slippage_bps']} bps slippage per side; open positions as if sold at the "
                       f"latest close. Slots stay at {_money(pr['slot_value'])} (profits aren't reinvested). The "
                       f"index line is {_money(pr['capital'])} put into the {bn} at the same start (no dividends).")
            _mom_curve(res, "Paper portfolio vs the index")
            st.markdown("**Paper holdings**")
            if len(res["holdings"]):
                _mom_table(res["holdings"], ["symbol", "entry_date", "entry", "qty", "price", "value", "pnl",
                                             "ret_pct"], names, "mom_hold")
            if res["pending"] is not None:
                ch = ms.changes(res["pending"]["target"], res["next_holdings"])
                st.caption(f"At the next open: buy {', '.join(ch['buy']) or 'nothing'}; sell "
                           f"{', '.join(ch['sell']) or 'nothing'}.")
            with st.expander("Each rebalance: what was bought, sold and kept"):
                st.dataframe(pd.DataFrame([{"Ranked on": e["signal_day"].date(), "Traded": e["trade_day"].date(),
                                            "Bought": ", ".join(e["buy"]), "Sold": ", ".join(e["sell"]),
                                            "Kept": ", ".join(e["keep"]),
                                            "Skipped (no open price)": ", ".join(e["skipped"])}
                                           for e in reversed(res["log"])]), hide_index=True, width="stretch")
            if len(res["trades"]):
                with st.expander(f"Sold positions ({len(res['trades'])})"):
                    _mom_table(res["trades"].sort_values("exit_date", ascending=False),
                               ["symbol", "entry_date", "entry", "exit_date", "exit", "qty", "pnl", "ret_pct"],
                               names, "mom_sold")
        with st.expander("Stop paper trading"):
            st.write("This deletes the start date; the tracker starts again from the next month-end if you restart.")
            if st.button("Stop and reset", type="secondary"):
                paper.stop(S)
                st.cache_resource.clear()
                st.rerun()
        st.caption(f"Start saved in {paper.path(S)}.")

    # ---- past record
    with st.expander("How the rule did in the past (on all stored history)"):
        st.write("The same rule and code as the paper tracker, run over the stored history. Loading every stock "
                 "takes a minute the first time.")
        if st.button("Show the past record") or st.session_state.get("mom_hist"):
            st.session_state["mom_hist"] = True
            hs = S["momentum"].get("history_start")
            got_h = load_momentum(str(hs) if hs else None)
            if got_h:
                ph, bh = got_h
                ends = [d for d in ms.month_ends(ph.dates) if len(ms.ranking(ph, d)) >= pr["top_n"]]
                if not ends:
                    st.write("Not enough history.")
                else:
                    h = ms.simulate(ph, bh, pr, S["costs"], ends[0])
                    c = st.columns(4)
                    c[0].metric("Per year", f"{h['ret_pct_yr']:+.1f}%" if h.get("ret_pct_yr") is not None else "n/a",
                                "% of capital, not compounded", delta_color="off")
                    if h.get("bench_ret_pct_yr") is not None:
                        c[1].metric(f"{S['benchmark']['index_name']} per year", f"{h['bench_ret_pct_yr']:+.1f}%")
                    c[2].metric("Worst fall", f"{h['max_dd_pct']:.1f}%")
                    if h.get("bench_max_dd_pct") is not None:
                        c[3].metric("Index worst fall", f"{h['bench_max_dd_pct']:.1f}%")
                    _mom_curve(h, f"From {ends[0]:%b %Y}", "Momentum rule (backtest)")
                    y = ms.yearly(h["equity"], bh, pr["capital"])
                    st.dataframe(y.rename(columns={"year": "Year", "pnl_pct_of_capital": "P/L % of capital",
                                                   "nifty500_pct": f"{S['benchmark']['index_name']} %",
                                                   "worst_fall_pct": "Worst fall in year %"}).round(1),
                                 hide_index=True, width="stretch")
                    st.caption("Backtest, not a promise. Stocks are those in the top by turnover at the time, "
                               "including ones since delisted. Index excludes dividends.")
    st.caption(DISCLAIMER)


def page_learned(_ov):
    from nse_research.momentum import learned, paper, strategy as ms
    pr, R, bn = ms.params(S), learned.RESEARCH, S["benchmark"]["index_name"]
    st.header("Learned list: monthly top 10 (paper only)")
    st.caption(
        f"A model learns from every past month which kinds of stocks did best over the next month, then picks "
        f"{pr['top_n']} at each month-end, {_money(pr['slot_value'])} each, bought at the next open and held until "
        "they drop off the next list. No stop. It relearns at the start of each quarter.")
    st.error(
        f"**Paper only.** In testing ({R['oos_period']}) it made {R['ret_low']}–{R['ret_high']}% a year with a worst "
        f"fall of {R['dd_low']}–{R['dd_high']}%, against {R['mom_ret']}% and {R['mom_dd']}% for the plain momentum "
        f"list. Over all of 2020–2026 the worst falls were deeper: {R['dd_all_low']}–{R['dd_all_high']}%, against "
        f"{R['mom_dd_all']}%. Its edge over momentum was {R['edge']:+.1f} points a year, but the likely range runs from "
        f"{R['edge_low']} to +{R['edge_high']}, so it isn't proven better. This page is the forward test.", icon="📝")
    state = paper.load(S, learned.NAME)
    names = {"rank": "Rank", "action": "Action", "symbol": "Stock", "score_pct": "Score", "mom_pct": "12-1 return %",
             "close": "Close ₹", "qty": "Qty", "above_200": "Above 200 DMA", "entry_date": "Bought",
             "entry": "Entry ₹", "price": "Now ₹", "value": "Value ₹", "pnl": "P/L ₹", "ret_pct": "Return %",
             "exit_date": "Sold", "exit": "Exit ₹"}
    if not state:
        st.write("Start it and the evening run makes the first list at the next month-end close.")
        if st.button("Start paper trading", type="primary", key="learned_start"):
            last = _with_store(lambda s: s.last_price_date())
            if last is not None:
                paper.start(S, last, name=learned.NAME)
                st.rerun()
        st.caption(DISCLAIMER)
        return
    start_after = pd.Timestamp(state["start_after"])
    days = [d for d in learned.saved_days(S) if d >= start_after]
    if not days:
        st.info(f"Paper trading is on. The first list is made by the evening run after the close on about "
                f"{ms.next_month_end(start_after):%a %d %b %Y}, and the paper portfolio buys at the next open.")
        st.caption(DISCLAIMER)
        return

    cur, prev = learned.load_list(S, days[-1]), learned.load_list(S, days[-2]) if len(days) > 1 else None
    top = cur["ranked"].head(pr["top_n"]).copy()
    before = list(prev["ranked"]["symbol"][:pr["top_n"]]) if prev else []
    ch = ms.changes(list(top["symbol"]), before)
    top["action"] = ["KEEP" if s in ch["keep"] else "BUY" for s in top["symbol"]]
    top["qty"] = (pr["slot_value"] // top["close"]).astype(int)
    st.subheader(f"The list from the {days[-1]:%d %b %Y} close")
    st.markdown(f"Next list after the close on about **{ms.next_month_end(days[-1]):%a %d %b %Y}**.")
    _mom_table(top, ["rank", "action", "symbol", "score_pct", "mom_pct", "above_200", "close", "qty"], names,
               "learned_list")
    if ch["sell"]:
        st.markdown(f"**Sell**: {', '.join(ch['sell'])}")
    made = pd.Timestamp(cur["made"])
    st.caption(f"Score = how much better (%) than the average stock the model expects next month; use it for the "
               f"order, not as a forecast. Made {made:%d %b %Y %H:%M} from {cur['train_months']} past months. "
               + (f"Left out for suspect price data: {', '.join(cur['left_out_bad_data'])}."
                  if cur["left_out_bad_data"] else ""))

    st.subheader("Paper trading")
    got = load_momentum(str((start_after - pd.Timedelta(days=40)).date()))
    if got is None:
        return
    panel, bench = got
    late = [d for d in days if pd.Timestamp(learned.load_list(S, d)["made"]).normalize() > d
            and len(panel.dates[panel.dates > d]) and pd.Timestamp(learned.load_list(S, d)["made"])
            > panel.dates[panel.dates > d][0] + pd.Timedelta(hours=9, minutes=15)]
    if late:
        st.warning("Made after the next open (the evening run was missed), so not a pure forward test for: "
                   + ", ".join(f"{d:%b %Y}" for d in late) + ". Only prices up to the month-end were used.")
    res = learned.simulate(S, panel, bench, days[0])
    if not res["log"]:
        st.info(f"Bought at the next open. Planned buys: {', '.join(top['symbol'])}.")
        st.caption(DISCLAIMER)
        return
    mom = ms.simulate(panel, bench, pr, S["costs"], days[0])
    c = st.columns(4)
    c[0].metric("Paper P/L", _money(res["equity"].iat[-1] - pr["capital"]), f"{res['ret_pct']:+.1f}% of capital",
                delta_color="off")
    c[1].metric("Momentum list, same days", f"{mom['ret_pct']:+.1f}%",
                f"{res['ret_pct'] - mom['ret_pct']:+.1f} pts vs momentum", delta_color="off")
    if res.get("bench_ret_pct") is not None:
        c[2].metric(f"{bn}, same days", f"{res['bench_ret_pct']:+.1f}%",
                    f"{res['ret_pct'] - res['bench_ret_pct']:+.1f} pts vs the index", delta_color="off")
    c[3].metric("Worst fall so far", f"{res['max_dd_pct']:.1f}%", f"momentum: {mom['max_dd_pct']:.1f}%",
                delta_color="off")
    st.caption("After brokerage, taxes and slippage. The momentum figure starts a fresh portfolio on the same day, "
               "so it can differ from the Momentum page. A few months can easily be luck: judge it after a year or more.")
    _mom_curve(res, "Learned list vs the index", "Learned (paper)")
    if len(res["holdings"]):
        st.markdown("**Paper holdings**")
        _mom_table(res["holdings"], ["symbol", "entry_date", "entry", "qty", "price", "value", "pnl", "ret_pct"],
                   names, "learned_hold")
    if len(res["trades"]):
        with st.expander(f"Sold positions ({len(res['trades'])})"):
            _mom_table(res["trades"].sort_values("exit_date", ascending=False),
                       ["symbol", "entry_date", "entry", "exit_date", "exit", "qty", "pnl", "ret_pct"], names,
                       "learned_sold")
    st.caption(f"Lists are saved in {learned.lists_dir(S)} and never rewritten. " + DISCLAIMER)


def page_alerts(_ov):
    st.header("Alerts and daily runs")
    a = S["alerts"]
    on = [k for k, v in a["channels"].items() if v]
    st.caption("After each daily run (19:45 on weekdays) the app raises alerts for: new BUY/SELL plans, your "
               "price levels, sectors changing quadrant, deals by watch-list investors, and failed steps. "
               f"Channels on: {', '.join(on) or 'none'} (settings.yaml → alerts.channels). Every alert is also "
               "listed here and in the day's report in data/reports/.")
    res = load_runs_alerts()
    runs, alerts = res if res else (pd.DataFrame(), pd.DataFrame())
    st.subheader("Latest daily run")
    if runs.empty:
        st.info("No daily run recorded yet. It runs at 19:45 on weekdays, or run "
                "`python -m nse_research.cli daily`.")
    else:
        r = runs.iloc[0]
        icon = {"ok": "✅", "partial": "⚠️", "failed": "❌"}.get(r["status"], "")
        st.markdown(f"{icon} **{r['status']}** · started {pd.Timestamp(r['started']):%d %b %Y %H:%M} · "
                    f"prices up to {r['price_day']}")
        st.dataframe(pd.DataFrame(r["steps"]).rename(columns={"name": "Step", "status": "Status",
                                                               "seconds": "Seconds", "message": "Note"}),
                     hide_index=True, width="stretch",
                     column_config={"Seconds": st.column_config.NumberColumn(format="%.1f")})
        with st.expander("Earlier runs"):
            st.dataframe(runs[["run_id", "status", "price_day", "started", "finished"]], hide_index=True)
    st.subheader("Alerts")
    if alerts.empty:
        st.write("No alerts yet.")
    else:
        kinds = sorted(alerts["kind"].unique())
        pick = st.multiselect("Kinds", kinds, default=kinds)
        v = alerts[alerts["kind"].isin(pick)]
        st.dataframe(v[["day", "kind", "title", "detail", "sent"]], hide_index=True, width="stretch", height=420)
    page_watchlist(_ov)
    if st.button("Send a test alert"):
        from nse_research.alerts.notify import send
        out = send([{"kind": "run_problem", "key": "test", "title": "Test alert from NSE Research",
                     "detail": "If you can read this, alerts reach you on this channel."}],
                   pd.Timestamp.today().date(), a)
        st.write(out or "No channel is switched on (alerts.channels).")


def _mask(d):
    if isinstance(d, dict):
        return {k: ("•••" if any(w in k.lower() for w in ("password", "token")) and v and not k.endswith("_env")
                    else _mask(v)) for k, v in d.items()}
    if isinstance(d, list):
        return [_mask(x) for x in d]
    return d


def page_settings(_ov):
    st.header("Settings in use")
    st.caption("Edit config/settings.yaml (or create config/settings.local.yaml) and restart the app.")
    p = S["profile"]
    c = st.columns(4)
    c[0].metric("Capital", f"₹{p['capital']:,.0f}")
    c[1].metric("Risk per trade", f"{p['risk_per_trade_pct']}% = ₹{S.risk_amount:,.0f}")
    c[2].metric("Max in one stock", f"{p['max_position_pct']}% = ₹{S.max_position_value:,.0f}")
    c[3].metric("Shorts", "F&O stocks only" if p["short_requires_fno"] else "allowed")
    st.json(_mask(dict(S)), expanded=False)


PAGES = {"Trade plans": page_plans, "My trades": page_trades, "Track record": page_track,
         "Momentum": page_momentum, "Learned list": page_learned,
         "Scorecard": page_scorecard,
         "Scanner": page_scanner, "Sectors": page_sectors,
         "Stock chart": page_chart, "Fundamentals": page_fundamentals,
         "Smart money": page_smart_money, "Backtest": page_backtest,
         "Alerts": page_alerts, "Data health": page_health, "Settings": page_settings}

if "nav_to" in st.session_state:  # must be set before the radio widget is drawn
    st.session_state["page"] = st.session_state.pop("nav_to")

ov = load_overview()
with st.sidebar:
    st.title("NSE Research")
    page = st.radio("Page", list(PAGES), key="page")
    if ov:
        st.caption(f"Database: `{DB.name}`\n\nLatest price day: {ov['last_price']}")
        ra = load_runs_alerts()
        if ra and not ra[0].empty:
            r0 = ra[0].iloc[0]
            st.caption(f"Last daily run: {pd.Timestamp(r0['started']):%d %b %H:%M}, "
                       f"{ {'ok': '✅ ok', 'partial': '⚠️ partial', 'failed': '❌ failed'}.get(r0['status'], r0['status']) }")
    if st.button("Reload data"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()
    st.caption("Phase 5 · scanner, trade plans, sectors, scenarios, alerts, backtest, fundamentals, smart money")

header(ov)
if ov is None:
    st.info(f"No database at `{DB}`. Follow the README: `python -m nse_research.cli init`, then "
            "`backfill-fast`, then `daily`. Or try `python -m nse_research.cli demo` first.")
else:
    PAGES[page](ov)
