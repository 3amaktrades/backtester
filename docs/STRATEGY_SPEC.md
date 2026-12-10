# Strategy spec: NQ + ES daily FVG first tap, 1-minute IFVG entry, flat by 4 PM

A complete description of the strategy and of how it was backtested, so it can be re-tested independently.
Every rule below is taken from the code that produced the results (Python, repo `backtester`, modules named in
brackets). Where the original code has a quirk, it is stated, so you can either copy it (to match the numbers) or
fix it (and expect small differences).

---

## 1. Data

| Item | Value |
|---|---|
| Source | Databento, dataset GLBX.MDP3 (CME Globex), schema `ohlcv-1m` |
| Symbols | `NQ.v.0` and `ES.v.0` (continuous front contract chosen by volume, unadjusted) |
| Period | 2021-12-06 to 2026-12-05 (about 60 months; months counted as 59.9) |
| Bar time | each 1-minute bar is stamped with its START time, in UTC; converted to America/New_York for all clock rules |
| Contract roll | Databento switches contract at 00:00 UTC. Prices are **additively back-adjusted**: at each roll, jump = first open of the new contract minus last close of the old one; every earlier bar is shifted by the sum of all later jumps (the newest contract keeps real prices). Gap sizes and distances are unaffected. |
| Traded as | micro futures: MNQ ($2 per NQ point) and MES ($5 per ES point). Tick = 0.25 point for both. |

**Daily candle**: CME trading day, 18:00 New York to 17:00 New York. Bars from 18:00 onward belong to the NEXT
calendar date (Sunday 18:00 belongs to Monday). Trading day of a timestamp = date of (New York time + 6 hours).
The first trading day in the file is dropped (it starts mid-session).

**Daily ATR ("daily range")**: 14-day simple average of the true range, where TR = max(high - low,
|high - previous close|, |low - previous close|). ATR for day k uses days k-13..k (including day k).

## 2. Sessions (New York time, start inclusive, end exclusive)

| Session | Time |
|---|---|
| asia | 18:00 - 24:00 |
| london | 00:00 - 07:00 |
| ny_premarket | 07:00 - 09:30 |
| ny_am | 09:30 - 12:00 |
| ny_lunch | 12:00 - 13:30 |
| ny_pm | 13:30 - 17:00 |

"Overnight" = asia, london or ny_premarket. **The session filter uses the session of the TAP, not the entry.**

## 3. Daily FVG and the first tap  [daily_fvg_first_touch.py]

Daily candles c1, c2, c3 (consecutive trading days):
- **Bullish FVG**: low(c3) > high(c1). Gap = [bottom = high(c1), top = low(c3)].
- **Bearish FVG**: high(c3) < low(c1). Gap = [bottom = high(c3), top = low(c1)].
- Gap size = top - bottom (points). Gap size in daily ranges = size / ATR of day c3.
  - small < 0.15, medium 0.15 - 0.35, big > 0.35.
- The gap exists only after c3 has closed. Scanning starts on the **first 1-minute bar of the trading day after c3**.

**First tap** (each gap is used once, the first time price comes back to it):
- bullish gap: the first 1m bar after formation with low <= top;
- bearish gap: the first 1m bar after formation with high >= bottom.
- Nothing else is required (no reaction needed). If that bar's session is not overnight, the gap is NOT traded
  (it is still "used up": there is no second chance on later taps).

## 4. Entry: 1-minute IFVG after the tap  [daily_fvg_ifvg.py, model A_1m]

Work in the "bullish frame" (for a bearish gap, flip every price: high <-> -low, etc.). For a bullish daily gap:
1. Look at 1-minute FVGs **against** the trade: a bearish 1m FVG = three 1m bars i-2, i-1, i with
   high(i) < low(i-2); its zone is [high(i), low(i-2)], top = low(i-2).
2. It counts only if its third bar i ended no earlier than **240 minutes before the tap bar**.
3. **Inversion** = the first later 1m bar that CLOSES above that FVG's top. The inversion bar must close
   **after the tap bar** (an FVG already inverted at or before the tap is ignored).
4. The inversion must happen **within 24 hours of the tap** and no later than the last bar of the first trading
   day whose daily close is beyond the gap's far edge (bullish: close < bottom). (Quirk: that day's own bars still
   count, the window ends at that day's 17:00 close.)
5. If several FVGs qualify, use the **earliest inversion bar**; ties go to the most recently formed FVG.
6. **Entry = open of the next 1m bar after the inversion bar, plus 1 tick** (buy: +0.25, sell: -0.25).

Bearish daily gap: mirror everything (bullish 1m FVGs: low(i) > high(i-2); inversion = a 1m close BELOW its
bottom; sell at the next 1m open minus 1 tick).

## 5. Stop, partial, breakeven, runner, flat at 4 PM  [daily_fvg_mnq_prop.legs + daily_fvg_flat_by_4pm.py]

Long example (shorts mirrored):
- **Stop** S = the gap's far edge exactly (bullish: gap bottom; bearish: gap top). Risk distance d = entry - S.
- **Partial**: 0.5R level T1 = entry + 0.5 d. **Runner target** T2 = entry + 2 d.
- A target counts as filled only if price trades **1 tick through** it (high >= T1 + 0.25). Fill at exactly T1/T2.
- Targets cannot fill on the entry bar itself (the stop can).
- When T1 fills: the partial micros exit at T1, and the runner's stop moves to **breakeven (the entry price)**,
  checked from the NEXT bar on.
- Runner exits at T2, or at the breakeven stop, or at the time exit.
- **Same-bar rule**: if the stop and a target are both touched in the same 1m bar, the STOP is counted first
  (conservative). This applies to the original stop vs T1 and to the breakeven stop vs T2.
- **Stop fill price** = stop level minus 1 tick slippage; if the bar OPENS beyond the stop (gap), fill at the open
  minus 1 tick. Breakeven exits therefore show -0.25 pts.
- **Flat by 4 PM ET**: whatever is open is closed at the close of the 15:59 bar of the position's trading day
  (the first weekday 16:00 after the entry). An Asia entry Monday 20:00 or a London entry Tuesday 03:00 both close
  at 16:00 Tuesday if still open.
- **No new entries between 16:00 and 18:00 ET.**
- Hard cap (never reached under the 4 PM rule): 20 trading days.

Per-micro gross result = leg1 points (partial) and leg2 points (runner).

## 6. Follower trades (the "either index" rule)  [daily_fvg_either_index.py]

When one index (the **leader**) has a plan trade from an overnight first tap, and the other index (the
**follower**) does NOT have its own plan trade in the same direction whose tap is within 24 hours of the leader's
tap, the follower is also traded:
- Direction = the leader's gap direction.
- Entry = the follower's OWN 1m IFVG, same rules as section 4, using the leader's tap time as the "tap"
  (follower 1m FVGs formed up to 240 min before it, inversion closing after it and within 24 h). There is no
  follower gap, so there is no "daily close beyond far edge" invalidation.
- **Stop ("matched")**: distance = (leader gap size / leader ATR) x follower ATR. Leader ATR = ATR of the leader
  gap's c3 day. Follower ATR = the ATR of the follower's daily row for the New York calendar date of the
  leader's tap. (Quirk: for a London / pre-market tap that row is the CURRENT, unfinished trading day, so it
  includes a little future data; for an Asia tap it is the previous completed day. Using the last completed day
  is the clean fix and should change little.)
- Everything else (partial, breakeven, 2R, flat by 4 PM, sizing, risk cap) as normal trades.
- Leaders = the own plan trades that passed the $3,500 risk cap at 4 micros (section 7).
- If both indices first-tap their own gaps, both are normal trades and neither gets a follower.
- Trades on NQ and ES can be open at the same time on the same account.

## 7. Sizing and filters

Commission (placeholder, not the real broker rate): **$0.62 per side per micro** ($1.24 round turn).
Risk per micro = stop distance x $/pt + $1.24. Trade risk = micros x risk per micro.
A trade is **skipped when its risk is above the max risk**. With n micros, k sell at 0.5R and n - k run.

| Plan | NQ | ES | Sold at 0.5R | Max risk per trade | Account |
|---|---|---|---|---|---|
| 150k | 4 MNQ | 4 MES | 1 of 4 | $3,500 | 150k |
| 50k safer | 3 MNQ | 2 MES | 1 of 3 (MNQ), 1 of 2 (MES) | $1,000 | 50k |
| 50k best | 4 MNQ | 3 MES | 2 of 4 (MNQ), 2 of 3 (MES) | $1,500 | 50k |

(Rule used for the split: k = floor(fraction x n + 0.5); 150k and safer use fraction 1/4, best uses 1/2.)

**A++ trades**: bearish gap + tap in asia + big gap (> 0.35 x ATR). Followers use the leader's gap labels.
**A++ "full port"**: on A++ trades only, micros = floor(daily loss limit / risk per micro), capped at 50 (50k) or
150 (150k) micros, same split fraction; taken even when the normal plan would skip it for the max-risk rule.

## 8. Prop account rules  [daily_fvg_mnq_eod.account_eod]

| | 50k | 150k |
|---|---|---|
| Max loss (trailing, end of day) | $2,500 | $7,500 |
| Daily loss limit | $1,500 | $4,500 |
| Buffer goal | +$1,500 | +$7,500 |

- P&L is booked when the whole position is closed; trades are processed in order of exit time; the "day" is the
  trading day of the exit.
- Floor = (highest end-of-day closed balance) - max loss. It moves up only at the end of a day and never locks.
- Open-trade drawdown counts: a trade's worst open loss = (worst adverse points from entry before the final exit,
  capped at stop + 1 tick) x $/pt x micros + $1.24 x micros. If balance - that worst open loss <= floor, the
  account **breaks** (flattened at the floor) and a fresh account starts on the next trade.
- Daily limit: if (day's closed P&L - the trade's worst open loss) <= -daily limit, the trade is flattened so the
  day loses exactly the daily limit, and no more trades that day.
- **Worst dip** = largest drop from the highest balance to the lowest point (including open drawdown).
- **Fresh-account test**: start a new account at the first trade of every month; record whether it reaches the
  buffer goal before breaking, and how many calendar days it takes.

## 9. Expected results (to check your re-test against)

Out-of-sample split: **pick period** = entries before 2025-01-01, **check period** = 2025-01-01 onward.
Green = trade P&L > 0 after commission. R = trade P&L / trade risk.

| Metric | 150k | 50k safer | 50k best |
|---|---|---|---|
| Trades (own / follower) | 378 (253 / 125) | 315 (203 / 112) | 326 (212 / 114) |
| NQ trades | 187 | 128 | 139 |
| Trades per month | 6.3 | 5.3 | 5.4 |
| % green | 77.0% | 76.5% | 77.3% |
| Average R per trade | 0.215 | 0.192 | 0.183 |
| $ per month | $1,624 | $549 | $785 |
| Worst dip | $4,868 | $1,968 | $2,377 |
| Worst month | -$2,613 | -$1,230 | -$2,011 |
| Account breaks | 0 | 0 | 0 |
| Longest losing streak | 4 | 4 | 4 |
| Median days to buffer (fresh accounts) | 150 | 68 | 55 |
| 2022 / 2023 / 2024 | $20,496 / $3,365 / $11,423 | $9,724 / $2,298 / $6,498 | $10,768 / $4,391 / $8,347 |
| 2025 / 2026 | $25,027 / $37,034 | $8,466 / $5,927 | $14,381 / $8,992 |
| Pick period $/mo, % green | $956, 74.8% | $502, 75.6% | $642, 75.7% |
| Check period $/mo, % green | $2,691, 80.4% | $624, 78.0% | $1,014, 79.8% |
| Breaks pick / check | 0 / 0 | 0 / 0 | 0 / 0 |

(Years are by exit date. Each period in the pick/check rows is run as its own fresh account.)

With A++ full port:

| | 150k | 50k safer | 50k best |
|---|---|---|---|
| A++ trades | 26 | 26 | 26 |
| $ per month | $2,479 | $777 | $906 |
| Worst dip | $6,257 | $2,114 | $2,389 |
| Breaks | 0 | 0 | 0 |
| Pick / check $/mo | $1,647 / $3,811 | $697 / $905 | $771 / $1,122 |

Breakdown of the 150k plan (for orientation): bearish 163 trades 82% green 0.30R; bullish 215 trades 73% green
0.15R; asia 152 / london 133 / ny_premarket 93 trades; small / medium / big gaps 87 / 119 / 171 trades
(0.11 / 0.21 / 0.27 R).

## 10. Example trades (150k plan, 4 micros, 1 sold at 0.5R)

Prices are NATIVE (real contract prices, not back-adjusted). Times are New York. Entry = next 1m open +/- 1 tick.

| # | Market | Type | Gap (market, dir, c1 → c3, native range) | Tap | Entry | Stop | 0.5R exit | Final exit | Result |
|---|---|---|---|---|---|---|---|---|---|
| 1 | NQ | own | NQ bearish, 2024-12-26 → 2024-12-30, 21742.75-21870.25 | 2025-01-06 06:38 (london) | 06:42 sell 21730.25 | 21870.25 (140 pts) | 09:16, +70 pts | 09:29 breakeven, -0.25 pts | +$133.54, 0.12R |
| 2 | ES | own | ES bearish, 2024-12-26 → 2024-12-30, 6036.25-6063.25 | 2025-01-06 07:46 (pre-market) | 07:56 sell 6035.25 | 6063.25 (28 pts) | 09:16, +14 pts | 09:30 breakeven, -0.25 pts | +$61.29, 0.11R |
| 3 | ES | follower of NQ | NQ bearish, 2025-01-23 → 2025-01-27, 21771.0-21855.5 | NQ tap 2025-01-30 20:56 (asia) | 21:03 sell 6118.25 | 16.73 pts (matched) | none | 2025-01-31 10:03 stopped, -16.98 pts | -$344.51, -1.01R |
| 4 | NQ | follower of ES | ES bearish, 2025-01-06 → 2025-01-08, 5975.0-5980.75 | ES tap 2025-01-15 08:40 (pre-market) | 08:52 sell 21291.25 | 22.26 pts (matched) | 08:54, +11.13 pts | 08:57 breakeven, -0.25 pts | +$15.80, 0.09R |
| 5 | NQ | own | NQ bearish, 2025-03-07 → 2025-03-11, 19686.75-19765.5 | 2025-03-12 08:30 (pre-market) | 09:19 sell 19673.0 | 19765.5 (92.5 pts) | none | 09:34 stopped, -92.75 pts | -$746.96, -1.00R |
| 6 | NQ | own, **A++** | NQ bearish, 2025-01-09 → 2025-01-13, 21037.0-21218.0 | 2025-01-13 18:06 (asia) | 18:11 sell 21039.0 | 21218.0 (179 pts) | 2025-01-14 08:26, +89.5 pts | 08:30 breakeven, -0.25 pts | +$172.54, 0.12R |

Check of example 1: 4 MNQ, 1 sells at 0.5R: 1 x (70 x $2 - $1.24) + 3 x (-0.25 x $2 - $1.24) = 138.76 - 5.22 = $133.54.
Risk = 4 x (140 x 2 + 1.24) = $1,124.96, R = 0.12.

## 11. Things that were tested and rejected (so you don't need to)

Holding past 4 PM (not allowed by the prop firms; it made more), skipping stacked ES gaps, skipping FOMC/CPI/NFP
days, time exits earlier than 4 PM, 1R / 1.5R / session-high-low runner targets, no breakeven, smaller max risk,
tighter stops with more micros, second taps of a gap, daily volume imbalances, gold / YM / RTY, adding size
mid-trade (only a tiny "house money" add on the 50k safer plan held up).

## 12. Known limitations

- 1-minute data only: the order of events inside one minute is unknown (the stop is assumed first).
- Commission is a placeholder; real fees and slippage were not modelled beyond 1 tick on stops and entries.
- The rules were designed after looking at all 5 years, so even the 2025-2026 check is not fully clean.
- The follower ATR quirk in section 6.
