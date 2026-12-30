# NSE Research: personal stock research and trade planning

> **Decision-support tool only. Not investment advice. The author is not a SEBI-registered
> investment adviser or research analyst.** Signals describe what the data shows; they do not
> predict outcomes. Data comes from free, unofficial sources and can be late, wrong or missing.

Built in phases, and each phase is confirmed before the next one starts:

| Phase | Scope | Status |
|---|---|---|
| 1 | Data layer, technical scanner on Nifty 500, dashboard | done |
| 2 | Backtest engine and win-rate statistics | done |
| 3 | Fundamentals and smart-money tracker | done |
| 4 | Sector rotation, trade plans, position sizing | done |
| 5 | Automation, alerts, forward scenarios | **this release** |

---

## 1. Setup on a Mac

You need Python 3.11 or newer. Check with `python3 --version`. If it's older, install it with
`brew install python@3.12`, or use the installer from python.org.

```bash
cd ~/path/to/nse-research
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                 # should end with "34 passed"
```

### Try it with demo data first (optional, 10 seconds)

```bash
python -m nse_research.cli demo
NSE_RESEARCH_DB=data/demo.duckdb streamlit run app/streamlit_app.py
```

All demo data is random, and every page shows a red **DEMO DATA** banner.

### Load real data

Run these one at a time and let each finish before starting the next. `backfill-fast` takes several
minutes, and the dashboard keeps running until you press Ctrl+C.

```bash
python -m nse_research.cli init            # Nifty 500 list + F&O list from NSE
python -m nse_research.cli backfill-fast   # 10 years of prices from Yahoo (~5-10 min, no delivery %)
python -m nse_research.cli daily           # NSE bhavcopy + delivery for recent days, then scan
streamlit run app/streamlit_app.py         # then open http://localhost:8501 in your browser
```

### Open the dashboard as a Mac app

```bash
bash scripts/install_mac_app.sh
```

This builds **NSE Research.app** in `~/Applications` (add `--system` to put it in `/Applications`).
Open it from Spotlight (Cmd+Space, "NSE Research") or Finder, or drag it to the Dock. It opens the
dashboard in **its own window**, not a browser tab (`app/desktop.py`, using pywebview, which the
install script adds to `.venv`). Each click starts the dashboard server in the background if it
isn't running already. It listens on this Mac only (127.0.0.1), and its output goes to
`data/logs/dashboard.log`. Closing the window leaves the server running so the next open is
instant; stop it with `scripts/stop_dashboard.sh`. If you move the project folder, run the install
command again.

`backfill-fast` gets you working in minutes. To replace the Yahoo history with NSE's own files
(more accurate, and includes delivery %), run this overnight. It's slow because NSE has to be
fetched politely, about 1.5 to 2 hours for 10 years. It's safe to stop and restart, since every
day is saved as soon as it's fetched and downloaded files are cached:

```bash
python -m nse_research.cli update --since 2016-01-01
```

### Daily run after market close

```bash
./scripts/install_mac_schedule.sh
```

This installs a launchd job that runs `daily` at **19:45, Monday to Friday**, by your Mac's
clock. Each run updates prices, scans, refreshes deals, filings and fundamentals, ranks sectors,
builds the trade plans, raises alerts and writes a report (section 4e). If your Mac isn't set to India time, edit `HOUR`/`MINUTE` in the script first. If the Mac
is asleep at 19:45, the job runs when it wakes up. Logs are in `data/logs/daily.log`. To test it
now: `launchctl start com.nseresearch.daily`.

Phase 3 data, the first time (each can be stopped and restarted; it carries on where it stopped):

```bash
python -m nse_research.cli fundamentals    # results + ratios for the universe (~20 min the first time)
python -m nse_research.cli smart-money     # shareholding filings, bulk/block deals, FII/DII (~25 min)
```

After that the `daily` job keeps them fresh by itself: every day it stores the day's bulk/block
deals and FII/DII flows, and re-fetches fundamentals and filings for up to 100 stocks that are
more than 7 days old (`smart_money.daily_limit`). Add `--symbols RELIANCE TCS` to try a few first.

Other commands: `python -m nse_research.cli health` shows what was fetched, from where, and
what failed. `scan` re-runs the scanner without downloading anything.

---

## 2. Settings

Every number lives in `config/settings.yaml`. To change one without editing the tracked file,
create `config/settings.local.yaml` with just the keys you want to override, e.g.

```yaml
profile:
  risk_per_trade_pct: 1.5
universe:
  mode: all_nse          # scan every NSE equity instead of Nifty 500
```

Current profile: capital ₹50,00,000, risk 2% per trade (₹1,00,000), at most 10% of capital
(₹5,00,000) in one stock, holding period 5 to 180 days. SELL means a real short. Because
multi-day shorts are only possible through F&O, bearish setups are marked as shortable only for
F&O stocks (`short_requires_fno: true`). Position sizing is in the trade plans (section 4d).

---

## 3. Data sources: limits and failure modes

| Source | Used for | Limits and failure modes | How the app copes |
|---|---|---|---|
| **NSE CM bhavcopy** (UDiFF from 8 Jul 2024; old `cmDDMONYYYYbhav` before) | Daily OHLCV, prev close, ISIN for every NSE equity | No official API for scripts. NSE blocks clients without browser headers, often blocks cloud/VPN IPs, and sometimes returns an HTML page with status 200. Published around 6 to 7 PM IST. No file on holidays. The format changed in July 2024 and may change again. Prices are **raw** (not adjusted for splits/bonuses). | Browser headers and cookies, retries with back-off, polite pacing. HTML responses are treated as "not found". Each format has its own parser, and a parser error moves on to the next source. Raw files are cached before parsing. |
| **NSE full bhavcopy** (`sec_bhavdata_full`) | Delivery qty and %, plus a backup copy of prices | Same access issues. Sometimes published later than the bhavcopy. Delivery is "-" for some series. | Primary delivery source, and the second price source. If it's missing, delivery shows as n/a. It's never guessed. |
| **NSE MTO files** | Delivery % (backup, long history) | Same access issues, and a fixed-width-ish text format | Fallback delivery source |
| **NSE index close file** (`ind_close_all`) | Nifty 500 benchmark | Same access issues | Falls back to Yahoo `^CRSLDX` |
| **Nifty 500 / F&O lists** | Universe, shortable stocks | Only the **current** list is public, so past index membership isn't available (a survivorship issue for Phase 2). The list changes twice a year. | Refreshed weekly. If a refresh fails, the stored list is kept. |
| **yfinance (Yahoo, `.NS`)** | Fast history, fallback prices | Unofficial and rate-limited, and breaks when Yahoo changes. No delivery data. Its `Close` is split-adjusted *as of today*. It sometimes misses or misdates Indian bonus issues. Delisted stocks disappear. Volume can differ from NSE's. | Prices are converted back to raw using Yahoo's split list, so they match NSE. Rows are tagged `source=yahoo`, and NSE always replaces them when it becomes available. The daily run re-tries NSE for Yahoo-filled days from the last 14 days. |

Phase 3 sources:

| Source | Used for | Limits and failure modes | How the app copes |
|---|---|---|---|
| **Screener.in company page** (`/company/SYMBOL/consolidated/`) | 12 years of annual results, 13 quarters, balance sheet, cash flow, ratios (debtor days, ROCE), quarterly shareholding (promoter/FII/DII/public), industry | A website, not an API: layout changes break parsing. No login needed, but be polite. Values are ₹ crore. Companies without subsidiaries have an empty consolidated page. | One page per stock per 7 days, 2 s apart, cached. Falls back to the standalone page, then to Yahoo. A page with no tables is logged as failed. |
| **Yahoo fundamentals (yfinance)** | Fallback when Screener fails | About 4 years of annual data, 5 quarters, no shareholding, no debtor days for many companies | Used only when Screener fails. Rows are tagged `source=yahoo`. |
| **NSE shareholding filings** (`corporate-share-holdings-master` API + the XBRL filing in NSE's archive) | Promoter % for every quarter since ~2014; FII, DII, **mutual fund**, government and non-institution %; every promoter and every holder above 1% by name; whether promoter shares are pledged | Quarterly, filed up to 21 days after quarter end. The list API needs NSE cookies and is unofficial. Each XBRL file is ~0.5 MB. Holders below 1% are not named. | The two latest filings per stock are read; filings are cached forever (a revision gets a new file). One source is used per stock and holder category so two sources' small differences don't show up as fake changes. |
| **NSE pledge API** | % of promoter shares pledged | Unofficial; answers an empty list when nothing is pledged | Empty + "no pledge" in the filing = 0%. Otherwise blank (never guessed). |
| **NSE bulk.csv / block.csv** (archive) | Bulk and block deals | Latest trading day only. NSE's history API for older deals often answers 503. | Stored daily, so the history builds up from the first run. The history API is tried on each run until it works once. |
| **NSE `fiidiiTradeReact`** | FII/DII cash-market buy/sell/net (₹ Cr) | Latest day only, provisional, market-wide (not per stock) | Stored daily. |

NSE's per-stock quote API (`/api/quote-equity`) refuses scripts (403), so sector and industry
come from Screener's classification.

### How fallback works

For each market day the app tries `price_sources` in order (`nse_udiff`, then `nse_legacy`, then
`nse_full_bhav`, then `yahoo`). It stores the first one that works and logs every attempt. A
weekday where *no* source has a file, and that is more than a day old, is recorded as a holiday
and not asked for again. Nothing in one source can stop the run: errors are logged and shown
on the **Data health** page.

### Split and bonus adjustment

Raw prices are stored exactly as published. Each split or bonus becomes a factor, taken from the
first of these that has it:

1. **NSE's daily corporate-action file** (`bc…csv` in the PR zip), which gives the exact terms:
   a 3:1 bonus is 1/4, a split from ₹10 to ₹2 is 1/5. The daily run reads any file from the last
   90 days it hasn't read yet (`data.corp_file_lookback_days`). An action the price clearly
   didn't follow, such as a postponed split, is ignored and logged.
2. **NSE's previous close**, when the price file carries an adjusted one on the ex-date:
   `prev_close(ex-date) / close(previous day)`. A changed ISIN confirms it for a stock that stopped
   trading for a few days first.
3. **An overnight gap of more than 40%.** This is only an estimate, because it includes that
   day's real move.

The factors are applied when data is read: to prices, to the trades on My trades, to past plans
on the Track record page and to price alerts. The chart page lists the ones it used. Ordinary
dividends, rights issues and small demergers are not adjusted.

---

## 4. Scanner rules (Phase 1)

Each rule fires or doesn't, and shows the exact numbers behind it. There is **no combined
score**. The "# Bull / # Bear" columns only count how many rules fired. All thresholds are in
`settings.yaml → scanner`.

| Rule | Fires when | Side |
|---|---|---|
| Uptrend / Downtrend | close > 20 > 50 > 200 DMA (or the reverse) | bull / bear |
| Golden / Death cross | 50 DMA crossed the 200 DMA in the last 10 days | bull / bear |
| RSI bullish / bearish zone | RSI(14) in 50 to 70 and rising / in 30 to 50 and falling | bull / bear |
| RSI overbought / oversold | RSI ≥ 70 / ≤ 30 | info |
| MACD cross | MACD(12,26,9) crossed its signal line in the last 3 days | bull / bear |
| N-day breakout / breakdown | close beyond the prior 20- or 55-day high/low on ≥ 1.5× average volume | bull / bear |
| Volume spike | volume ≥ 2× the prior 20-day average (side follows the day's move) | bull / bear |
| High delivery | delivery ≥ 50% and ≥ 1.2× its 20-day average (side follows the day's move) | bull / bear |
| Outperforming / Underperforming | return minus Nifty 500 return is positive (negative) over both 63 and 126 days | bull / bear |
| Near support / resistance | within 1 ATR of a swing-pivot level | info |

**Support and resistance:** swing highs and lows (5 bars each side) over the last 250 days.
Pivots within 0.5 ATR of each other merge into one level, and each level shows how many times
price touched it. **ATR** is Wilder's 14-day ATR, also shown as a % of price. Stocks with less
than 210 days of history, or under ₹1 crore average daily turnover, are skipped, and the count
of skipped stocks is shown.

To add a rule, write a function in `nse_research/scanner/rules.py` that returns a `Signal`
with a reason, and add it to `RULES`.

## 4b. Backtest (Phase 2)

Run it after `daily` (or `backfill-fast`) has stored history. If the dashboard is running, press
**Ctrl+C** in its terminal first (or use a second terminal), because commands typed into the
dashboard's terminal don't run:

```bash
cd ~/trader && source .venv/bin/activate
git fetch && git checkout phase2-backtest && git pull
pip install -r requirements.txt
```

Then:

```bash
python -m nse_research.cli backtest                       # all setups, all stored history (a few minutes)
python -m nse_research.cli backtest --setups L_golden_cross S_death_cross
python -m nse_research.cli backtest --symbols RELIANCE TCS   # quick check
```

It prints a summary table and saves the run (the last 5 runs are kept). Open the **Backtest**
page in the dashboard for the detail of each setup. The Scanner's reasons panel also shows
which backtested setups fired on today's bar, with their historical record.

### Setups tested

| id | Rule |
|---|---|
| L_breakout_long | Close above the prior 55-day high, on volume ≥ 1.5× its 20-day average |
| L_breakout_short | Close above the prior 20-day high, on volume ≥ 1.5× its 20-day average |
| L_breakout_rs | 20-day breakout on volume, and beating the Nifty 500 over 63 and 126 days |
| L_trend_start | Close > 20 > 50 > 200 DMA for the first time |
| L_golden_cross | 50 DMA crosses above the 200 DMA |
| L_macd_uptrend | MACD crosses above its signal line, close above the 200 DMA |
| L_rsi_50_uptrend | RSI crosses above 50, close above the 200 DMA |
| L_volume_up | Volume ≥ 2× average on an up day, close above the 50 DMA |
| L_delivery_up | Delivery ≥ 50% and ≥ 1.2× its average on an up day, close above the 50 DMA |
| S_breakdown_long / S_breakdown_short | Mirror of the breakouts (55 / 20-day low), shorts |
| S_trend_start | Close < 20 < 50 < 200 DMA for the first time, short |
| S_death_cross | 50 DMA crosses below the 200 DMA, short |
| S_macd_downtrend | MACD crosses below its signal line, close below the 200 DMA, short |
| S_volume_down | Volume ≥ 2× average on a down day, close below the 50 DMA, short |

Shorts are only taken on F&O stocks (multi-day shorts need futures). `L_delivery_up` needs
delivery % history, which only NSE files have, so it shows 0 trades until you run the NSE backfill.

**Which stocks are tested** (`backtest.universe`):

- `top_turnover` (default): on each signal day, only the `top_n` (500) most-traded stocks *that
  day* by 20-day average turnover. This is a point-in-time stand-in for "the Nifty 500 back
  then": it includes stocks that later fell out or were delisted (no survivorship bias), but
  not the thousands of small stocks the full NSE backfill also stores. The run log says how
  many stocks were ever in the top 500 (typically 1,000+ over ten years).
- `all_stored`: every stored stock that passes the liquidity filter (₹5 cr/day on the signal day).
- `current`: today's universe only (has survivorship bias).

ETFs and other fund units (ISIN starting `INF`, e.g. GOLDBEES, LIQUIDETF, NIFTYBEES) are never
backtested: they aren't company shares, and a liquid fund's tiny daily range would put the stop
inside the costs. For the same reason any stock whose ATR is below 0.5% of its price
(`min_atr_pct`) is skipped on that day.

**Splits NSE didn't flag.** Normally a split or bonus is detected because NSE's file carries an
adjusted previous close on the ex-date. Some older files (and ETF unit splits) don't, so the
stock appears to crash 50–99% overnight. Since cash-segment stocks can move at most 20% a day,
an overnight gap of more than 40% that NSE didn't flag is treated as a corporate action and
adjusted (`data.gap_action_min`). The daily update does this automatically for new days; for
history already stored, run once:

```bash
python -m nse_research.cli repair-splits                       # large gaps only
python -m nse_research.cli repair-splits --since 2025-12-01    # also NSE's exact terms from that day
```

`--since` also finds the smaller bonuses (1:2, 1:3, 1:4 and so on) that move the price by less than
40%. It downloads one 0.6 MB file per trading day, so a year takes a few minutes.

Run `python -m nse_research.cli check-data` after a backfill. It lists one-day moves above 25% in
split-adjusted prices (usually a split or bonus that wasn't detected) and the backtest trades
that lost more than 2R, so a data problem can't hide inside the results. To add a setup, add a
function and a `Setup(...)` entry in `nse_research/backtest/setups.py`.

### How each trade is simulated

All numbers below are in `config/settings.yaml` under `backtest:` and `costs:`.

- **Signal** on the close of day *t*. **Entry** at the open of day *t+1*, plus slippage
  (10 bps each side).
- **Stop** = entry ∓ 2 × ATR(14) of the signal day. **Target** = entry ± 2R, where R is the
  distance to the stop.
- Each day: if the open gaps through the stop or target, the trade fills **at the open**
  (so gaps can make a loss bigger than 1R). If the same bar touches both stop and target,
  the **stop is assumed first** (conservative). Otherwise the stop or target price fills.
- **Time exit** at the close after 60 trading days. If the stock stops trading (delisted,
  suspended) the trade closes at its last close (`data_end`). Trades still running today are
  shown as `open` and left out of the statistics.
- **Size** from your profile: risk 2% of capital per trade, capped at 10% of capital per stock.
- **Costs** per trade: brokerage (0.03%, max ₹20 per order), STT, exchange charges, SEBI fee,
  stamp duty, GST and DP charges. Longs use cash-delivery rates; shorts use stock-futures rates.
- **Liquidity** is checked as of the signal day (average turnover ≥ ₹5 cr, price ≥ ₹20), not
  today, so a stock that was illiquid back then is excluded back then.
- One open trade per stock per setup at a time.

### Statistics shown

- **Win rate** = net-profitable trades / closed trades, with a 95% **Wilson** confidence range.
- **Expectancy** in R and in %, average win and loss, **profit factor** (gross wins / gross losses).
- **"Hit nR before stop"**: "this setup historically hit 2R before its stop X% of the time
  over N trades", for 1R, 2R and 3R. It is a historical frequency, never "X% chance".
- **Confidence label**: fewer than 30 trades = **LOW** (treat as anecdote), 30–99 = moderate,
  100+ = higher. Small samples are flagged everywhere they appear.
- **Max drawdown**: trades are replayed through a ₹50 lakh account with 10 position slots
  (signals that arrive while all slots are full are skipped), and the peak-to-trough fall of
  that equity curve is reported. If losses use up all the capital, the replay stops there and the
  drawdown shows 100%.
- **Out-of-sample**: the last 30% of trades by entry date are reported separately. A setup
  whose edge disappears out-of-sample is probably curve-fit.
- **Walk-forward**: for each year, the stop/target pair (from a 3 × 3 grid of 1.5/2/3 ATR ×
  1.5/2/3 R) that worked best over the previous 3 years is picked, then tested on that year
  only. Only trades that had closed before the year began are used for picking.
  Out-of-sample and walk-forward cover **different years** (walk-forward starts once 3 years
  of history exist, out-of-sample is only the last 30%), so they can disagree. The column
  `wf_fixed_expectancy_r` ("Same years, fixed stop/target") shows the default stop/target (3 ATR / 2R) over the
  walk-forward years: if walk-forward is much better than that, the gain came from re-picking
  the stop and target (usually the wider 3 ATR stop); if they are close, those years were simply better.
- Results by year, by exit reason, and the full trade list (CSV download).

### Caveats you should read

- **Survivorship bias.** `backfill-fast` only fetches today's Nifty 500 from Yahoo, so stocks
  that fell out or were delisted are missing and results look better than reality. Running
  `python -m nse_research.cli update --since 2016-01-01` (slow, resumable) stores every NSE
  stock for every day, including later-delisted ones; the backtest then uses all of them. The
  Backtest page shows what share of trades came from Yahoo data and from stocks no longer in
  the universe.
- **Historical index membership** isn't available free, so the universe is "every stock that
  was liquid at the time", not "the Nifty 500 at the time".
- **Shorts** assume you could hold a futures position through rollovers at no extra cost;
  in reality, rollover spreads, lot sizes and ban periods add friction.
- Past frequencies don't guarantee future ones, especially across market regimes.

---

## 4c. Fundamentals and smart money (Phase 3)

### Fundamental screen

Every metric is a plain formula on reported numbers, so you can check it against the company's
results. The **Fundamentals** page lists them with the formula next to each value.

| Metric | Formula |
|---|---|
| Sales / profit growth | CAGR of annual sales / net profit over 3 and 5 years (blank if either end is a loss) |
| Quarter growth | latest quarter vs the same quarter a year earlier |
| ROCE | Screener's ROCE row; else (PBT + interest) / (equity + borrowings) |
| ROE | net profit / average of the last two years' equity (share capital + reserves) |
| Debt / equity | borrowings / (share capital + reserves), latest balance sheet |
| Interest cover | (PBT + interest) / interest, last 12 months |
| Cash conversion | 3 years of operating cash flow / 3 years of net profit |
| Free cash flow | Screener's FCF row over 3 years (else operating + investing cash flow) |
| Debtor days | receivables / sales × 365, now vs 3 years ago |
| P/E | today's close / last 4 quarters' EPS |
| P/E vs sector | P/E / median P/E of profitable stocks in the same industry in the stored universe (needs 4+ peers; else the broader industry group) |
| Promoter holding, pledge | latest filing, change over 4 quarters; % of promoter shares pledged |

Flags (thresholds in `fundamentals.flags` in settings.yaml):

| Red flag | Fires when |
|---|---|
| Promoter shares pledged | pledged ≥ 10% of promoter shares |
| Promoter stake falling | down ≥ 2 points over 4 quarters |
| Sales shrinking | 3-year sales CAGR below 0 |
| Losses in recent quarters | net loss in 2+ of the last 4 quarters |
| Latest quarter profit down sharply | down 30%+ vs a year earlier |
| Low return on capital | ROCE < 10% (ROE < 10% for banks/NBFCs/insurers) |
| High debt | debt/equity > 1 (not for lenders) |
| Interest barely covered | interest cover < 3× (not for lenders) |
| Profits not turning into cash | 3-year operating cash flow < 0.6× profit (not for lenders) |
| Customers paying slower | debtor days up 30+ over 3 years |
| Expensive vs sector | P/E ≥ 1.5× the industry median |
| Loss-making | last 12 months' profit below 0 |

Green flags: strong 3-year growth (sales and profit both 15%+ a year), ROCE 20%+ (ROE 18%+ for
lenders), almost debt-free (D/E ≤ 0.1), operating cash ≥ profit, promoter stake up 2+ points,
P/E ≤ 0.7× the industry median.

Banks, NBFCs and insurers borrow and lend as their business, so the debt, interest-cover, ROCE and
cash-flow rules don't apply to them. They are spotted from their result layout (a "Financing
Profit" or "Deposits" row).

The Scanner page shows the number of red and green fundamental flags next to each stock, has a
"maximum red flags" filter, and each stock's reasons now include its fundamental flags and any
smart-money activity.

### Smart-money tracker

**All of it is delayed.** Shareholding is quarterly and filed up to 21 days after the quarter,
so a change can be 3 to 15 weeks old. Deals are end of day. A stake change says who bought, not
what happens next.

- **Stake changes**: FII, DII, mutual fund and promoter % in each stock's latest filed quarter vs
  the one before, when the change is at least 0.5 points (`smart_money.min_stake_change_pp`).
- **Well-known investors**: every holder named in the latest two filings (all promoters and
  anyone above 1%): new above 1%, increased, reduced, or "exited / below 1%". Names are matched
  against your watch list in `smart_money.investors` (regular expressions on the name as filed,
  e.g. `KACHOLIA` or `MUKUL MAHAVIR AGRAWAL`). Edit the list freely.
- **Bulk and block deals**: the last 90 days, each with client, side, quantity, price and value,
  plus a per-stock net buying summary. Watch-list names are marked.
- **FII / DII flows**: daily net buying in the cash market, market-wide.

## 4d. Sector rotation and trade plans (Phase 4)

### Sector rotation (`sectors` in settings.yaml)

Sectors are NSE's "Industry" for each Nifty 500 stock. A sector needs at least 3 stocks
(`min_members`). Every number is a plain formula on adjusted closing prices:

- **Sector index**: the equal-weighted average of its stocks' daily returns, compounded from 100.
  Equal weight means one giant company doesn't stand in for the whole sector. A daily move above
  40% (`max_daily_move_pct`) is left out as a probable bad tick.
- **Relative strength (RS)** over n days = sector return − Nifty 500 return over the same n
  days, in percentage points. Shown for 21, 63 and 126 days.
- **RS momentum** = RS over 63 days (`rank_by`) today − the same RS 21 days ago
  (`momentum_days`). Positive means the lead is growing or the lag is shrinking.
- **Quadrant**, the idea behind a relative-rotation graph:

  | | RS momentum > 0 | RS momentum ≤ 0 |
  |---|---|---|
  | **RS > 0** | Leading | Weakening |
  | **RS ≤ 0** | Improving | Lagging |

  **Rising** sectors are Leading or Improving, and the Sectors page highlights them.
- **Breadth**: % of the sector's stocks above their 50 and 200 DMA, today and 21 days ago.
- **Rank**: by RS over 63 days only, with the change from 21 days ago. Nothing is blended into a score.
- **Strongest stocks** in a sector: its stocks above their 50 DMA, ranked by their own RS over 63
  days, with any setup that fired today.

### Trade plans (`trade_plan` in settings.yaml)

**Paper only** since 30 Dec 2026 (`plan_status.paper_only`): plans are still made and tracked every day, but they are
labelled "paper only" in the app, alerts, report and CLI, because the live plans were losing and nothing tested in
research round 6 fixed them. Set it to `false` to remove the labels.

A **candidate** is a stock where one of the backtested setups (section 4b) fired on the latest
day. Long setups give **BUY** (cash delivery). Short setups give **SELL** (stock futures, so F&O
stocks only).

| Item | Rule |
|---|---|
| Entry zone | last close ± 0.25 × ATR (`entry_zone_atr`). The plan assumes you fill near the next open; recompute the levels from your actual fill. |
| Stop, ATR (default) | entry ∓ 2 × ATR(14), the same stop the backtest used, so the hit rates refer to this stop. |
| Stop, structure | `stop_method: structure`: 0.25 ATR beyond the nearest support (resistance for a short), used only if it is 1–4 ATR away. Otherwise the ATR stop is used, and the plan says why. |
| Target 1 | the nearest resistance (support for a short) if it is 1.5R–3R away (`min_rr`, `t2_r`), else 2R (`t1_r`). |
| Target 2 | 3R (`t2_r`). |
| Risk:reward | target distance ÷ stop distance. |
| Quantity | (capital × risk %) ÷ risk per share, rounded down, then capped so the position is at most 10% of capital. |
| ₹ P/L | quantity × move, after brokerage, STT, exchange, SEBI, stamp and GST (section 4b). Slippage is not included. |
| History | "this setup historically reached 2R before its stop X% of the time over N trades", from the stored backtest, at the smallest tested R level at or above the target. Never "X% chance". Under 30 trades it is labelled **LOW CONFIDENCE**. |

**AVOID** replaces BUY/SELL when any of these fires, and each is listed with its numbers:
no setup fired; long and short setups fired together; ATR missing; a short on a non-F&O stock;
the nearest resistance (support for a short) less than 1R away; every fired setup lost money in
the backtest over at least 30 trades; a long with 3 or more fundamental red flags; or a quantity
of zero.

**Warnings** don't change the signal: size capped by the 10% limit, position above 5% of the
20-day average turnover, futures lot rounding, a sector moving against the trade, RSI stretched,
stale data, or a stop that differs from the backtest's.

**About your sizing settings.** With 2% risk (₹1,00,000) and a 10% cap (₹5,00,000), the cap binds
whenever the stop is less than 20% away, which is nearly always for a 3 ATR stop. So most plans
show "Size capped", and the actual risk is around 0.3–0.6% of capital. That is the cap doing its
job. Raise `max_position_pct` only if you want risk to reach the 2%.

Command line:

```
python -m nse_research.cli sectors          # ranked sector table + reasons for rising sectors
python -m nse_research.cli plans            # BUY and SELL plans from the latest scan
python -m nse_research.cli plans --all      # include AVOID, with the reasons
```

## 4e. Daily automation, alerts and forward scenarios (Phase 5)

### The daily run (`python -m nse_research.cli daily`)

One after-close run, in this order. Each step is timed, and its outcome is saved in the `runs`
table and shown on the **Alerts** page:

| Step | What it does |
|---|---|
| prices | today's bhavcopy, delivery and index closes (NSE, Yahoo fallback) |
| scan | the technical scanner and today's backtested setups |
| deals and flows | bulk/block deals and FII/DII flows |
| shareholding, fundamentals | up to 100 stale stocks each (`smart_money.daily_limit`) |
| sectors | sector rotation table |
| trade plans | BUY/SELL/AVOID plans, saved per day so the next run can see what is new |
| alerts | the alert rules below |
| report | `data/reports/YYYY-MM-DD.md`: run steps, alerts, BUY/SELL plans with their scenarios, rising sectors |
| notify | sends the new alerts on the channels you switched on |

If a step fails, the run carries on (`daily.keep_going`). Steps that need the failed one are
marked "skipped", and the failure becomes an alert. `daily --no-fetch` reruns everything from
stored data, with no downloads and no notifications (`--no-send`).

### Alerts (`alerts` in settings.yaml)

| Kind | Fires when |
|---|---|
| new_signal | a stock has a BUY or SELL plan that it didn't have on the previous plan day |
| price_level | a stock on your watch list closes above / below your level (on the day it crosses) |
| sector_turn | a sector moves into Leading or Improving, or out of Leading |
| investor_deal | a bulk/block deal by a name on `smart_money.investors` |
| run_problem | a step of the daily run failed, or prices are older than the last trading day |
| trade_exit | a trade you recorded reached its stop or a target, its signal flipped, or it hit the max holding days (see My trades below) |

**Watch list.** Add price alerts on the dashboard's Alerts page: pick a stock, an "above"
and/or "below" price and an optional note. Or press **Watch this plan** on a BUY/SELL trade
plan to watch its stop and target 1. The list is saved in `data/watchlist.yaml`, next to the
database and out of git. Adding a stock again replaces its levels. Entries under
`alerts.watchlist` in `settings.local.yaml` still work too. Levels are actual closing prices,
as your broker shows them. After a split or bonus, a level set earlier is moved to the new
share terms (entries in settings files have no date, so change those yourself).

Each alert is stored once per day, so rerunning the day doesn't send it twice. Channels:

- **macos** (on by default): a notification in Notification Centre. Allow notifications for
  "Script Editor" in System Settings → Notifications if none appear.
- **email** (off by default): one digest per run via SMTP. With Gmail, create an "app password"
  (Google Account → Security → 2-Step Verification → App passwords), then in
  `config/settings.local.yaml` (not in git):

  ```yaml
  alerts:
    channels: {macos: true, email: true}
    email: {smtp_host: smtp.gmail.com, smtp_port: 587, user: you@gmail.com, to: you@gmail.com}
  ```

  Then put the password in the environment the daily job sees, by adding
  `export NSE_ALERT_SMTP_PASSWORD='xxxx xxxx xxxx xxxx'` to `scripts/run_daily.env`. That file
  is git-ignored and `run_daily.sh` reads it.
- **telegram** (off by default): create a bot with @BotFather, send it one message, then set
  `alerts.telegram.chat_id` and `NSE_ALERT_TELEGRAM_TOKEN` the same way.

Test with `python -m nse_research.cli alerts --test`, or the button on the Alerts page.

### My trades: record what you took, see the P/L, get exit alerts

On a BUY or SELL plan, open **I took this trade**, check the price and quantity your broker
gave you (the stop and targets are copied from the plan) and press **Save trade**. Trades
not on a plan can be added by hand on the **My trades** page.

My trades shows open trades valued at the latest close, closed trades, and totals: open
(unrealised) and closed (realised) P/L in rupees after brokerage and taxes, R multiple (P/L ÷
the rupees you risked to the stop) and win rate. When you exit with your broker, record it with
**Close trade**. Trades are saved in `data/trades.yaml`, out of git.

After each daily run a `trade_exit` alert fires, once per trade and event, when:

| Event | Rule |
|---|---|
| stop | a day's low (long) / high (short) reached your stop |
| t1 / t2 | a day's high (long) / low (short) reached target 1 / 2 (a gap through T2 sends only T2) |
| flip | today's plan for the stock points the other way (SELL on a long, BUY on a short) |
| time | the trade has been open `profile.holding_days_max` days |
| split | the stock had a split or bonus: the alert gives your new share count, entry, stop and targets |

Every day since your entry is checked on every run, so a stop or target reached on a day whose
prices loaded late still raises an alert, with the date it happened. After a split or bonus the trade is
shown in the new share terms (`data/trades.yaml` keeps what you recorded), and an earlier alert that
only the split caused is cleared.

These are end-of-day checks on daily highs and lows, not live prices: a stop can be hit
during the day well before the evening alert, so place a stop order with your broker too.

### Track record: how the app's own plans actually did

The **Track record** page follows every BUY and SELL plan the daily run saved forward on real
daily prices, whether or not you took it, so you can see if the app is any good before trusting it
with money. The rules are fixed in advance and the same for every plan (`nse_research/plans/track.py`):

| Step | Rule |
|---|---|
| Entry | The next trading day's open, only if it opens inside the entry zone. Otherwise the plan is **not filled** and left out of the results, as the plan tells you to skip it. |
| Repeats | While a plan for the same stock and direction is still being followed, a repeat signal is not counted again. |
| Exit | Whichever comes first: the stop, target 1, or the close after `backtest.max_hold_days` (60) trading days. A gap through the stop or target exits at that day's open. If the stop and target are both inside one day's range, the stop is assumed. |
| Splits | Prices, levels and quantity of plans made before the ex-date are put in the new share terms. |
| R | Move in your favour ÷ (entry − stop). +1R = made what it risked, −1R = hit the stop. |
| ₹ P/L | The plan's quantity, after brokerage and taxes, before slippage. |
| vs Nifty 500 | The index's % change over the same days (close before entry to the exit close). |

It shows plans followed, % that made money, average R, total ₹ P/L and the average move against
the Nifty 500. Under `backtest.min_trades_reliable` (30) finished plans it says **LOW CONFIDENCE**:
that few results can easily be luck. Plans still running are listed at the latest close and kept out
of the totals. The daily report gets a one-line summary under "Track record".

### Momentum: a monthly top-10 list to paper-trade (`momentum` in settings.yaml)

A separate strategy from the daily trade plans, from research round 4. At each month-end the **Momentum** page ranks
the stocks in the top 500 by turnover that day that close above their 200 DMA (and pass the backtest's liquidity
filters) by their 12-month return ignoring the latest month (12-1 momentum). Hold the top 10, one equal slot each
(₹5L on ₹50L, never above `profile.max_position_pct`), from the next day's open until the next month-end. No stop.

- **The list**: this month's top 10 with BUY / KEEP, and what to SELL, compared with your paper holdings (or last
  month's list before you start). A provisional view shows who would come in or go out if the month ended today.
- **Paper trading**: press *Start paper trading*. The paper portfolio is formed at the next month-end close and
  bought at the next open, so results are a true forward test. Value is after costs and slippage, against the
  Nifty 500 over the same days, with the current and worst fall. Only the start date is saved
  (data/momentum_paper.yaml); everything else is worked out from prices with the fixed rule.
- **Past record**: the same code over all stored history, year by year.
- **Drawdowns**: in research the rule fell 42% (before Nov 2023) and 31% (after) from its peak. The page warns
  in red, and again when the paper portfolio is `drawdown_warn_pct` below its peak.
- CLI: `python -m nse_research.cli momentum` prints the list.

### Learned list: a monthly top 10 picked by a model, paper only (`learned` in settings.yaml)

From research round 6. A boosted-tree model learns from every past month which stocks beat the others over the next
month (34 price, volume and delivery inputs) and ranks the same liquid stocks at each month-end. In testing it did about
as well as momentum with smaller falls, but not provably better, so it only runs on paper beside it.

- The daily run makes the list on the month's last trading day (about 2 extra minutes) and saves it in
  data/learned_lists/. A saved list is never rewritten, and the paper portfolio uses only saved lists. If that evening's
  run is missed, the next one makes the list from prices up to the month-end only, and the page says it was late.
- The recipe is fixed in momentum/learned.py. The start date is in data/learned_paper.yaml.
- Stocks with an unexplained split-size price jump in the last year are left out.

### Scorecard: your trades, the app's plans and momentum vs Nifty 500, month by month (`scorecard` in settings.yaml)

One page that puts three ways of trading side by side, each against the Nifty 500:
**My trades** (data/trades.yaml), **App plans** (the Track record, plans followed forward) and the
**Momentum paper** portfolio.

- Trades and plans count in the month they **closed**, after brokerage and taxes; open ones are left out of the
  months (your open trades' unrealised P/L is shown in the totals). Momentum counts the change in the paper
  portfolio's value over the month, open positions included.
- **% of capital** = the month's ₹ P/L ÷ `profile.capital` (momentum: ÷ its own capital), the fair comparison
  with the index's % change. For trades and plans, "vs Nifty, same days" compares each trade's move with the
  index over that trade's own days.
- **Low confidence** below `backtest.min_trades_reliable` (30) closed trades/plans, or below
  `scorecard.min_months_reliable` (12) months of momentum paper trading.
- The evening run writes `data/reports/scorecard-YYYY-MM.md` once, on its first run after a month ends
  (`scorecard.write_monthly_report`; the schedule is unchanged), and the daily report links to it.
- CLI: `python -m nse_research.cli scorecard [--month 2026-11]`.

### Forward view: bull / base / bear scenarios

**These are scenarios, not predictions.** They show a range the stock's own history and its
reported numbers make plausible. They don't say which case will happen. Two separate views,
each with its arithmetic shown (`scenarios` in settings.yaml):

1. **Trend view, next 63 trading days.** Take every past day when the stock was in the same
   trend state as today (uptrend: close above its 200 DMA and 50 DMA above the 200; downtrend:
   both below; otherwise mixed). Look at its return over the following 63 days. Bear = 25th
   percentile, base = median, bull = 75th percentile, so half of those periods ended between
   bear and bull. With fewer than 250 matching days, all days are used and the view says so. The
   windows overlap, so the page also shows how many separate 63-day periods that is.
2. **Earnings and valuation view, next 12 months.**
   Price = today × (1 + EPS growth) × (P/E then ÷ P/E now).
   - **Base:** EPS grows at the 3-year profit CAGR and the P/E stays the same.
   - **Bull:** growth is 10 points higher and the P/E moves up to the sector median (if that is higher).
   - **Bear:** growth is 10 points lower and the P/E moves down to the sector median (if that is lower).
   - Growth is clipped to −30% … +40%.
   - Loss-making companies get no valuation view.

They appear on each trade plan, where they also show whether each case ends past the target or
beyond the stop. They're on the Stock chart page, and in the daily report for BUY and SELL plans.
The Sectors page has a trend view per sector. It is built from the sector's current members over
10 years, so it carries survivorship bias. On the command line:
`python -m nse_research.cli scenarios RELIANCE`.

## 5. Project layout

```
config/settings.yaml          all settings
nse_research/
  settings.py                 loader (+ settings.local.yaml override)
  data/http.py                HTTP client: retries, pacing, raw-file cache
  data/sources/nse.py         NSE parsers (bhavcopy x2, full bhavcopy, MTO, indices, lists)
  data/sources/yahoo.py       yfinance fallback (+ split un-adjustment)
  data/store.py               DuckDB tables and queries
  data/adjust.py              split/bonus detection and adjustment
  data/pipeline.py            fetch orchestration and fallback
  indicators/core.py          DMA, RSI, MACD, ATR, volume, delivery, relative strength
  indicators/levels.py        swing-pivot support/resistance
  scanner/rules.py            the rules above, each with its reason text
  scanner/engine.py           runs rules over the universe
  cli.py                      command line
  demo.py                     synthetic demo database
  backtest/setups.py          the backtested setups (entry rules)
  backtest/engine.py          trade simulator, sizing, costs applied per trade
  backtest/costs.py           Indian brokerage, STT, exchange, SEBI, stamp, GST, DP
  backtest/stats.py           win rate + CI, expectancy, drawdown, out-of-sample, walk-forward
  fundamentals/model.py       the common shape every fundamentals source is parsed into
  fundamentals/sources/       Screener page parser, Yahoo fallback
  fundamentals/metrics.py     growth, ROE/ROCE, debt, cash conversion, P/E ...
  fundamentals/flags.py       red/green flags, P/E vs sector median
  fundamentals/screen.py      metrics + flags for every stored company
  fundamentals/pipeline.py    fetch with fallback and a 7-day refresh
  smartmoney/nse.py           shareholding list + XBRL filing, pledges, deals, FII/DII parsers
  smartmoney/tracker.py       stake changes, named-holder changes, deal summaries
  smartmoney/pipeline.py      daily deals/flows, weekly filings
  sectors/rotation.py         sector index, RS, RS momentum, quadrants, breadth
  plans/trade_plan.py         BUY/SELL/AVOID, entry, stop, targets, sizing, ₹ P/L, history
  momentum/strategy.py        monthly 12-1 momentum top 10: ranking, rebalance changes, simulation
  momentum/paper.py           paper-trading start date (data/momentum_paper.yaml)
  momentum/learned.py         learned monthly list: inputs, model, saved lists, paper portfolio
  scorecard.py                monthly scorecard: your trades, app plans, momentum paper vs Nifty 500
  scenarios/forward.py        bull/base/bear scenarios: trend view and earnings/valuation view
  alerts/rules.py             alert rules (new signals, price levels, sector turns, deals, run problems)
  alerts/notify.py            macOS notification, email and Telegram digests
  automation/daily.py         the daily run: every step timed, logged, and kept going on failure
  automation/report.py        the daily Markdown report
app/streamlit_app.py          dashboard: Scanner, Trade plans, Momentum, Sectors, Stock chart, Fundamentals, Smart money, Backtest, Alerts, Data health, Settings
scripts/                      daily run + macOS launchd installer
tests/                        pytest suite
```

The database is `data/nse_research.duckdb`, and downloaded files are cached in `data/cache/`.
Neither is committed to git. The app stores **every** NSE equity each day, not just the Nifty 500,
so switching to `universe.mode: all_nse` needs no new downloads, and stocks that later get
delisted stay in the history (useful against survivorship bias in Phase 2).

## 6. Known limitations

- **Symbol renames** (e.g. after a merger or name change) split one company's history into two
  symbols. ISIN-based stitching is still to do.
- **Historical index membership** isn't available for free (see the backtest caveats above).
- The NSE parsers were written against NSE's published layouts and tested on sample files.
  The first real download is the real test: if NSE has changed something, the Data health
  page will show which file failed, and Yahoo fills in meanwhile.
- End-of-day only. No intraday data.

## 7. Checking that Phase 1 works

1. `python -m pytest -q` passes.
2. `init` reports about 500 universe symbols and about 200 F&O symbols.
3. After `backfill-fast` and `daily`, the **Data health** page shows recent days sourced from
   `nse_udiff` with delivery from `nse_full_bhav`, and the benchmark covering about 10 years.
4. The **Scanner** lists stocks with reasons, and the **Stock chart** for a stock you know
   matches your broker's chart (allowing for split adjustment).

## 8. Checking that Phase 2 works

1. `python -m pytest -q` passes (61 tests, 25 of them for the backtester).
2. `python -m nse_research.cli backtest --symbols RELIANCE TCS INFY` finishes in seconds and
   prints a table.
3. A full `python -m nse_research.cli backtest` finishes in a few minutes and the **Backtest**
   page shows every setup, with trades from about 10 years.
4. Pick one trade from the trade list and check it on your broker's chart: entry at the next
   day's open, and an exit at the stop, target or after 60 days.

## 9. Checking that Phase 3 works

1. `python -m pytest -q` passes.
2. `python -m nse_research.cli fundamentals --symbols RELIANCE TCS HDFCBANK` fetches 3 companies
   from Screener and prints the screen summary. On the **Fundamentals** page, check a few numbers
   (sales, net profit, ROCE, promoter %) against the company's Screener page.
3. `python -m nse_research.cli smart-money --symbols RELIANCE TCS HDFCBANK` reads their filings.
   On the **Smart money** page, the FII/DII % for the latest quarter should match NSE's
   shareholding pattern for that quarter.
4. After the full `fundamentals` and `smart-money` runs, the **Data health** page shows how many
   stocks failed, and why.

## 10. Checking that Phase 4 works

1. `python -m pytest -q` passes.
2. `python -m nse_research.cli sectors` prints about 20 sectors. Check one: on the **Sectors**
   page, a sector marked Leading should have outperformed the Nifty 500 over 3 months (RS > 0)
   and by more than it did a month ago.
3. Run `python -m nse_research.cli backtest` if the stored backtest is older than the setups,
   then open **Trade plans**. For one BUY, check by hand: stop = close − 3 × ATR,
   T2 = close + 3 × (close − stop), quantity = min(₹1,00,000 ÷ (close − stop), ₹5,00,000 ÷ close).
4. Every plan shows its reasons, each AVOID shows why, and each hit rate names its number of trades.

## 11. Checking that Phase 5 works

1. `python -m pytest -q` passes.
2. `python -m nse_research.cli daily --no-fetch` finishes, prints each step with "ok", and writes
   `data/reports/<latest price day>.md`.
3. `python -m nse_research.cli alerts --test` shows a Mac notification.
4. The **Alerts** page shows the run and its alerts, and a trade plan shows its bull / base /
   bear scenarios with the working.
5. After the next 19:45 run, `data/logs/daily.log` ends with the step table, and a new report is in
   `data/reports/`.
