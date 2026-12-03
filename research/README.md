# Research round 1: wider stop and filters (2026-11-29)

Re-run: `PYTHONPATH=. .venv/bin/python research/round1_filters.py` (read-only; writes data/research/round1/).

Outcome: `backtest.stop_atr` changed from 2.0 to 3.0. The market, sector and smart-money filters were not adopted.

Data: NSE prices 2016-01-01 to 2026-11-27, 1,894 stocks (point-in-time top 500 by turnover, delisted stocks included).
All results are after costs and slippage. In-sample (IS) = entries before 2023-11-17, out-of-sample (OOS) = after.
Every threshold was fixed before the run (taken from settings.yaml); nothing was tuned. Database opened read-only.

## Headline (all long setups pooled; avg R per trade, hit rate)

| Variant | IS avg R | OOS avg R | OOS hit rate | OOS trades | Verdict |
|---|---|---|---|---|---|
| Today: 2×ATR stop | +0.09 | -0.09 | 33% | 48,170 | |
| 3×ATR stop | +0.19 | -0.04 | 37% | 37,619 | Better in both periods, in all 9 long setups |
| 3×ATR + market filter (Nifty 500 above 200 DMA) | +0.16 | -0.08 | 35% | 30,090 | Worse. Longs bought when the market was below its 200 DMA did better (IS +0.51R vs +0.22R; OOS +0.14R vs -0.02R) |
| 3×ATR + sector Leading/Improving | +0.24 | +0.02 | 40% | 15,079 | Looked good, but it was survivorship bias: like-for-like (only stocks with a sector) the filter adds nothing (OOS +0.017 pass vs +0.017 fail) |
| 3×ATR + no fundamental red flags (100 stocks with data) | +0.29 | +0.02 | 40% | 18,108 | Small but consistent: trades with a red flag did worse in all 9 setups OOS (pooled about -0.03R OOS, -0.14R IS). Thin data |
| 3×ATR + promoter/FII buying | +0.34 | -0.12 | 35% | 1,527 | Fails out of sample; small samples |

Shorts lose in every variant (about -0.2R OOS). The market filter makes them much worse (-0.50R).

## Why the sector result was misleading
Sector labels exist only for today's Nifty 500 members. Those stocks did much better than stocks that later dropped out
(OOS +0.02R vs -0.17R), so any filter that keeps only them looks good. Comparing like with like removes the gain.

## Per long setup, 3×ATR vs 2×ATR, OOS avg R
breakout_long -0.075 -> -0.007; breakout_rs -0.066 -> -0.010; breakout_short -0.108 -> -0.049; delivery_up -0.057 -> -0.011;
golden_cross -0.130 -> -0.065; macd_uptrend -0.086 -> -0.048; rsi_50_uptrend -0.096 -> -0.082; trend_start -0.057 -> -0.005;
volume_up -0.126 -> -0.064.

## Caveats
- Fundamental filter only covers 100 stocks with statement history; results assumed public 60 days after quarter end.
- Shareholding history for FIIs is only 2-14 quarters, so the smart-money test is weak.
- Filters were applied after the fact to the 3×ATR trade list (a skipped trade does not free the stock for an earlier re-entry).
- Script: research/round1_filters.py on branch claude/project-thread-24rfxv. Full tables: ~/trader/data/research/round1/.

# Round 2 (2026-11-29): targets at resistance vs fixed R multiples

Question: set targets at the nearest resistance instead of fixed 2R/3R? Script: research/round2_targets.py
(read-only). All variants use the 3×ATR stop and the same entries. OOS = entries from 2023-11-17. Nothing was tuned:
the thresholds are the ones already in settings.yaml.

Pooled longs, avg R after costs:

| Variant | IS | OOS | OOS trades |
|---|---|---|---|
| fixed 2R target (backtest today) | +0.181 | -0.039 | 37,976 |
| current plan rule (skip under 1R, T1 at resistance if 1.5-3R) | +0.188 | +0.024 | 14,518 |
| fixed 2R, skip if resistance under 1.5R | +0.190 | +0.038 | 13,749 |
| T1 at nearest resistance, skip under 1.5R | +0.191 | +0.039 | |
| half at nearest, half at next resistance, skip under 1.5R | +0.216 | +0.038 | |

- Where the target sits barely matters. With a 3×ATR stop the nearest resistance is almost always under 1R away or
  there is none (new highs), so a resistance target rarely differs from 2R.
- The skip rule is what helps: longs with resistance under 1.5R away lost OOS (under 1R -0.08R, 1-1.5R -0.21R),
  longs with no resistance overhead made +0.07R. Skipping improved OOS in all 9 long setups, at about 64% fewer trades.
- Shorts got worse with the skip rule, so it applies to longs only.
- Outcome: trade_plan.min_room_r 1.0 -> 1.5 for longs (min_room_r_short stays 1.0). Targets stay 2R/3R.
- Caveat: each variant gates one-trade-per-symbol separately, so a skipped signal does not block a later one; the skip
  variants therefore take some trades the fixed-2R run never took.

# Round 3 (2026-11-29): stop-loss methods, with and without the 1.5R skip rule

Script: research/round3_stops.py (read-only). Target 2R of each variant's own stop, except trail (no target).
Pooled longs, avg R after costs (OOS = entries from 2023-11-17):

| Stop | No skip IS | No skip OOS | Skip IS | Skip OOS | Skip OOS trades | Median stop (ATR) |
|---|---|---|---|---|---|---|
| 3×ATR (current) | +0.196 | -0.031 | +0.203 | **+0.038** | 13,326 | 3.1 |
| Support - 0.5 ATR | -0.016 | -0.151 | -0.033 | -0.143 | 24,573 | 1.3 |
| Hybrid (closer of support/3 ATR, min 1.5 ATR) | +0.078 | -0.096 | +0.080 | -0.047 | 17,870 | 1.8 |
| Per setup (breakout level / 50 DMA - 0.5 ATR) | +0.044 | -0.116 | +0.004 | -0.098 | 19,436 | 1.6 |
| Breakeven at +1R, then 3 ATR chandelier, no target | +0.141 | -0.078 | +0.137 | -0.015 | 12,425 | 3.1 |
| Time stop 15 days if +1R not reached | +0.071 | -0.043 | +0.071 | -0.001 | 15,378 | 3.1 |
| Time stop 20 days | +0.103 | -0.030 | +0.108 | +0.018 | 14,768 | 3.1 |

- Every stop tighter than 3 ATR is worse in both periods: normal noise stops the trades out before they work.
- Trailing wins more often (46% vs 40% OOS) but gives up the big winners, so it loses on average.
- Time stops don't help.
- 3×ATR + skip is the best variant in 6 of 9 long setups OOS. The three exceptions (golden_cross with trail, macd_uptrend
  with per-setup stop, rsi_50 with 15-day time stop) are the best of 14 tries per setup and not consistent IS, so they
  are treated as noise.
- Shorts lose with every stop (OOS -0.15R to -0.43R).
- Outcome: keep the 3×ATR stop and 2R/3R targets, plus the 1.5R skip rule for longs (round 2).
- The account-drawdown column in this run's summary is broken (exit_reason label); fixed in the script, R and ₹ unaffected.

# Round 4 (2026-11-29): signal ranking and a momentum portfolio

Script: research/round4_ranking.py (read-only). One ₹50L account, 10 slots, costs included.
IS = 2017-02 to 2023-11-17, OOS = 2023-11-17 to 2026-11-27. Each period starts from a fresh ₹50L.

**A. Which signals fill the 10 slots** (3×ATR stop, 2R target). The account takes only about 250 of the 24,000 OOS signals.

| Order | No skip IS %/yr | No skip OOS %/yr (max DD) | With skip OOS %/yr |
|---|---|---|---|
| Most liquid first (today) | +2.6 | +8.8 (20%) | -2.2 |
| Delivery % vs its average | +21.7 | +10.7 (17%) | +1.6 |
| Combo (RS + volume + delivery) | +21.4 | +9.1 (34%) | -1.6 |
| Relative strength | +25.2 | -9.3 (57%) | +0.7 |
| Volume surge | +7.7 | -20.0 (65%) | -2.5 |
| Random (average of 20) | +11.4 | -5.0 (38%) | +2.7 |

- The ranking result is noisy: RS looks best IS and is among the worst OOS. Only the delivery ranking beat random in both periods.
- With the skip rule, every order is close to zero OOS. **At account level the PR 13 skip rule doesn't help**; per-trade R improves, but the
  account picks from a smaller pool.

**B. Momentum, top 10 each month, ₹5L each.** Nifty 500 (price index): IS +19.3%/yr, max DD 38%; OOS +11.9%/yr, max DD 19%.

| Variant | IS %/yr (DD) | OOS %/yr (DD) |
|---|---|---|
| 12-1 month momentum | +52.8 (42%) | **+28.7 (31%)** |
| 12-1, keep while in top 20 | +52.1 (39%) | +28.4 (33%) |
| 12-1 plus a 3×ATR stop | +50.1 (40%) | +22.0 (34%) |
| 6-1 month momentum | +48.7 (28%) | +12.6 (36%) |
| Near 52-week high | +22.4 (23%) | +11.9 (31%) |

- 12-1 momentum beat the index by a wide margin in both periods. It is the strongest result of the four rounds, and it matches the
  published evidence (NSE runs momentum indices on the same idea). Drawdowns are deep, 31-42%. Stops cut the return.
- Caveats: returns are simple (no compounding) on a fixed ₹5L per slot; the index excludes dividends (about 1-1.5%/yr); a stock that
  stops trading is sold at its last close; 2020-21 small/mid-cap boom inflates IS.

## Round 5: volatility-squeeze breakouts (`round5_squeeze.py`)
Breakouts (20/55-day high on volume, and breakout + RS) filtered to those following a squeeze: yesterday's BB width, ATR% or 20-day range in the stock's lowest 20% of the past 250 days (threshold not tuned). Current rules apply (3xATR stop, 2R target, 60-day max hold, costs), and the account is ₹50L with 10 slots.
Result (2026-11-29): all squeeze variants were better or similar in-sample but worse OOS: −0.16 to −0.19R vs −0.04R for plain breakouts (SE ~0.03R), and win rate ~32% vs 37%. No variant beat the Nifty 500 in any period. Not adopted.
