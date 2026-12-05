# How the engine works

## Time and bars

* Every bar is stamped with its **open** time in UTC (Databento does the same).
  A 15-second bar stamped 14:30:15 covers 14:30:15 to 14:30:29 and is
  **closed** at 14:30:30.
* Seconds with no trades have no 1-second bar, so a 15-second bucket with no
  trades simply doesn't exist. Bars are never invented.
* The CME trading day starts at 18:00 New York time. Sunday 18:00 belongs to Monday.

## What happens on each bar

1. **Fill orders** placed at earlier closes, using only this bar's prices.
2. **Forced exits**: on the last bar before a contract roll, and (if you set
   `force_flat_at`) on the last bar before that New York time.
3. **Record equity** at the bar's close.
4. **Call your strategy** with all closed bars up to and including this one.
   Anything you order now can fill on the next bar at the earliest.

## Fill rules

| Order | Fills when | Price |
|---|---|---|
| Market (`ctx.buy()`) | next bar | that bar's open + slippage |
| Buy limit (`limit=`) | price trades *below* the limit (`limit_fill="touch"` allows equal) | the limit, or the open if it opened lower |
| Buy stop (`stop=`) | price trades at or above the stop | the stop + slippage, or the open + slippage if it gapped |
| Stop-loss | price reaches it | the stop - slippage, or the open if gapped through |
| Take-profit | price trades *through* it | the target, or the open if gapped through |

Sells are the mirror image. Other rules:

* One position at a time. Entry orders only fill while you are flat.
  A market order that can't fill at the next open is cancelled; limit and
  stop entries keep waiting (use `good_for_bars=` to expire them).
* If an entry fills in the middle of a bar, the same bar can stop you out but
  can't pay your target. We don't know the order of prices inside the bar, so
  we assume the worse case.
* If one bar touches both your stop and your target, the stop is assumed.
  With 1-second data (`fine_bars`), the bar is replayed second by second
  instead, so this guess is only needed when both happen in the same second.
* Moving your stop (`ctx.set_stop_loss`) takes effect from the next bar.

## Costs

`commission_per_side` is charged on entry and exit, per contract.
`slippage_ticks` is added against you on market fills, stop entries, stop-losses
and forced exits. Limit fills and targets get no slippage (they're resting orders).

| Contract | Tick | $ per tick | $ per point |
|---|---|---|---|
| NQ | 0.25 | 5.00 | 20 |
| ES | 0.25 | 12.50 | 50 |
| MNQ | 0.25 | 0.50 | 2 |
| MES | 0.25 | 1.25 | 5 |

## Rolls

`NQ.v.0` follows whichever contract has the most volume, with unadjusted prices,
so the price jumps on roll day. The engine sees the contract change in the
`instrument_id` column, closes any open trade at the last bar of the old
contract, and cancels pending orders. `ctx.new_contract` is True on the first bar
of the new contract so your strategy can reset its levels.

## Higher timeframes

Declare `timeframes = ["5min", "1h"]` on your strategy and read them with
`ctx.tf("5min")`. A 5-minute bar only shows up once all of it has closed: the
09:30 bar appears when the base bar ending at 09:35 closes.

## How we prove there is no lookahead

`tests/test_lookahead.py` runs a strategy that uses every ICT detector and
higher timeframes, then reruns it on a copy where every bar after time T is
replaced with random prices. Every decision, trade and equity value before T
must match exactly. It also checks that bar arrays are read-only, and that the
bar after the current one cannot be read at all.

## Statistics

| Stat | Meaning |
|---|---|
| Net P&L | after commissions and slippage |
| Win rate | share of trades with net P&L > 0 |
| Profit factor | gross wins / gross losses |
| Expectancy | average net $ per trade |
| Average R | average result in units of initial risk (needs a stop-loss) |
| Max drawdown | largest drop from a peak in the bar-by-bar equity curve, $ and % |
| Sharpe / Sortino | from daily P&L, annualized with 252 days |
| Ambiguous trades | trades where stop-first had to be assumed |

## Not supported yet

* Scaling in/out (partial exits) and more than one position at a time
* Stop-limit orders
* Several instruments in one strategy (e.g. SMT divergence between NQ and ES)
