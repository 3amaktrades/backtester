# Backtester

A backtesting engine for **NQ and ES futures**, built so you can test any
trading idea, especially ICT-style ones, without fooling yourself.

You write each idea as a small strategy file (or just change settings in a
config file). The engine handles data, order fills, costs, sessions, contract
rolls and results, the same way for every strategy.

## What it guarantees

| Rule | What it means for you |
|---|---|
| **No peeking at the future** | Your strategy only sees bars that have closed. Swings, FVGs, sweeps etc. become usable only on the bar where they are actually confirmed. Tests prove this by scrambling future data and checking nothing in the past changes. |
| **Realistic fills** | Market orders fill at the next bar's open. Limit orders need price to trade *through* your level. Stops that get gapped fill at the worse open price. |
| **Stop vs target on the same bar** | If one bar touches both, the stop is assumed first, unless you give it 1-second data, in which case it replays that bar second by second and knows which came first. The report counts how often each happened. |
| **Costs on every trade** | Commission per side plus slippage (default 1 tick) on market and stop fills. |
| **Futures rolls** | A trade is never held across a contract roll on unadjusted continuous data. |
| **New York time** | Sessions and killzones use New York time with daylight saving handled. |

## Quick start (no data account needed)

```bash
pip install -e ".[dev,databento]"
python -m backtester run configs/example.toml --synthetic   # runs on generated fake prices
pytest -q                                                    # 55 tests, about 2 seconds
```

Results land in `results/...`: `report.html` (open in a browser), `trades.csv`,
`equity.csv`, `stats.json`, `summary.txt`.

## Getting real data (Databento)

1. Save your API key as an environment variable called `DATABENTO_API_KEY` on
   your computer. Never put it in a file in this repo or paste it in chat.
2. Ask for a **free price quote** first:
   ```bash
   python -m backtester cost --symbols NQ ES --schema ohlcv-1s --start 2021-01-01 --end 2026-01-01
   ```
3. Download. It shows the price again and asks `y/N` before buying anything,
   saves month by month into `data/raw/`, and never re-buys a month you already have:
   ```bash
   python -m backtester download --symbols NQ ES --schema ohlcv-1s --start 2021-01-01 --end 2026-01-01
   ```
4. Build 15-second bars from the 1-second data:
   ```bash
   python -m backtester build-bars data/raw/NQ.v.0_ohlcv-1s 15s data/bars/NQ_15s.parquet
   ```

## Testing an idea

1. Copy `strategies/_template.py` to a new file and write your rules in `on_bar`.
2. Copy `configs/example.toml`, point `[strategy] class` at your file, and set
   your parameters, costs, and time range.
3. `python -m backtester run configs/my_idea.toml`

To try many settings at once, add a `[sweep]` section with lists of values; every
combination is run and ranked in `sweep.csv`.

## ICT building blocks (`backtester/ict`)

All detectors take one closed bar at a time and report what became known on that bar.

| Tool | What it finds |
|---|---|
| `SwingDetector(left, right)` | Swing highs/lows; known only after `right` bars close |
| `FVGDetector(min_size, full_fill)` | Bullish/bearish fair value gaps, plus when each is first entered, hits 50% (CE), and is fully filled |
| `SweepDetector(reclaim_bars)` | Liquidity sweeps of any level you add (swing, Asia high, PDH...) vs real breaks |
| `MarketStructure(swing_left, break_on)` | BOS and MSS (close or wick break), with the order block left behind |
| `SessionRangeTracker("asia")` | Session high/low, known once the session ends |
| `DailyLevels()` | Previous day high/low and the New York midnight open |
| `premium_discount`, `ote_zone`, `retracement` | Dealing range and OTE math |

Killzone times are in `backtester/sessions.py`. Sources disagree on exact times,
so treat them as defaults and override them in your strategy.

## Project layout

```
backtester/
  data/        Databento download, Parquet storage, resampling, roll detection, fake data
  engine/      the backtest loop, orders and fills, the Strategy interface
  ict/         ICT concept detectors
  sessions.py  New York time, trading day, killzones
  stats.py     P&L, drawdown, profit factor, expectancy, win rate, Sharpe...
  report.py    CSV/JSON/HTML output
strategies/    your strategies (one file each)
configs/       run settings (one TOML file per test)
tests/         proof that fills and no-lookahead rules hold
docs/          how the engine works, in plain language
```

See [docs/how-it-works.md](docs/how-it-works.md) for the details behind every rule.
