# Strategy spec: New York open reversal (NQ, confirmed by ES)

Give this file to Claude in the `backtester` repo. The strategy is already written and runs.
It is a **mechanical version** of the open reversal taught by the YouTube trader Nq Cam. Where he uses
judgement, a fixed rule was chosen, so a result here is a result for these rules, not for him.

## Files

| File | What it is |
|---|---|
| `strategies/cam_open_reversal.py` | The strategy (`CamOpenReversal`), all settings in `params` |
| `strategies/run_cam_test.py` | Back-adjusts the 1m data, runs it, reports in R |
| `results/cam_open_reversal/` | `summary_r.txt`, `trades_r.csv`, `report.html` |

```bash
python -m strategies.run_cam_test                        # all data
python -m strategies.run_cam_test 2022-01-01 2024-01-01  # a period (overwrites the result files)
```

## Data and costs

NQ and ES 1-minute bars, continuous, back-adjusted at rolls. New York time. Trades one MNQ ($0.62 per side,
1 tick slippage). Stop is assumed first if a bar hits both stop and target. 4h candles start at 18, 22, 02,
06, 10, 14.

## Rules (written for a long; a short is the exact mirror)

**Skip the day:** FOMC decision days (list in the code) and the third Friday of the month.

**At 9:30, from closed data only**
- Marked lows and highs, only if not yet taken: previous day, Asia (18:00-00:00), London (02:00-05:00),
  equal lows and highs (15m swings, 2 bars each side, within 0.02% of price, last 5 days).
- Unfilled 15m, 1h and 4h gaps from the last 5 days.
- Midnight and 8:30 opening prices.
- **Draw:** the latest 1h gap event (a gap forming, or a gap closed through). Bullish = longs allowed,
  bearish = shorts only. This stands in for "name where price should go".

**Fake-out, from 9:30**
1. NQ takes a marked low or trades into an unfilled bullish gap.
2. ES does the same with its own levels.
3. The NQ low is below both the midnight and 8:30 opens.
4. Build-up: in the hour before the open up to the low, two swept swing lows sat within 0.02% of each other,
   or price made a first dip after 9:30 and then a deeper one.

**Entry**
- The first 1m close above the top of the last bearish 1m gap of the drop (within 30 bars before the low).
- Fill at the next bar's open. Signal bar must close after 9:30 and no later than 11:00.
- Stop: one tick under the low since 9:30.
- Target: the nearest of marked highs, unfilled bearish gaps and the high since 9:30. Skip if under 1R.
  Cap at 2R.
- Skip if a bearish 5m or 15m gap formed since 9:30 sits at the stop, or up to 25% of the risk below it.

**After entry**
- No break-even, no partials. Close at 11:30.
- One more try that day only after a lower low (for shorts, a higher high).

## First result (all data, Dec 2021 to Dec 2026, after costs)

| | Trades | Win | Average | Total |
|---|---|---|---|---|
| All | 551 | 37.0% | -0.041R | -22.4R |
| Break-even at +1R | 551 | 29.4% | -0.051R | -28.3R |
| Long | 268 | 35.1% | -0.116R | -31.2R |
| Short | 283 | 38.9% | +0.031R | +8.8R |

By year: 2022 +22.8R, 2023 -2.3R, 2024 -20.7R, 2025 -15.3R, 2026 -3.7R. Median stop 34 points.

**Verdict: does not pass.** The pass line set beforehand was +0.2R per trade over at least 100 trades.

Checks done: the existing 64 tests pass; cutting off all data after June 2022 left the earlier 57 trades
identical, so no look-ahead was found in that period.

## Where this differs from the trader (read before changing anything)

- The draw and the build-up are crude stand-ins. The build-up test is lenient.
- Because the high since 9:30 is always nearer than any untouched level above it, the target is in practice
  almost always that high (capped at 2R).
- Not included: CISD, SMT, sponsorship, choosing the leading index, news days beyond FOMC, seconds charts,
  his discretion on which level matters.

## If you test changes

Change one rule at a time. Choose it on 2022-2024 only, then check it once on 2025-2026. Trying many
variants on all the data and keeping the best one will produce a good-looking result that means nothing.
