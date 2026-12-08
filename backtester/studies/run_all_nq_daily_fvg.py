"""Re-run every NQ daily FVG study and write an index of where the data lives.

    python -m backtester.studies.run_all_nq_daily_fvg

All outputs go under results/nq_daily_fvg/ (kept on disk, not in git). Each folder
has summary.md (plain-language definitions + tables), summary_*.csv tables, and the
per-FVG / per-trade data as CSV and Parquet.
"""
from __future__ import annotations

from pathlib import Path

from backtester.studies import (
    daily_fvg_1m_entry, daily_fvg_entries, daily_fvg_final_reports, daily_fvg_first_reaction, daily_fvg_gap_failure, daily_fvg_high_winrate, daily_fvg_ltf_fvg_targets, daily_fvg_partials, daily_fvg_setup2_focus, daily_fvg_mnq_prop, daily_fvg_mnq_eod, daily_fvg_write_reports, daily_fvg_ict_combos_breakdowns, daily_fvg_ict_models, daily_fvg_first_touch, daily_fvg_reaction,
    daily_fvg_ifvg, daily_fvg_ifvg_stops, daily_fvg_stops_targets, daily_fvg_timing_liquidity, daily_fvg_touch_reaction,
)

ROOT = Path("results/nq_daily_fvg")

INDEX = """# NQ daily FVG study: data index

Data: Databento NQ.v.0 1-minute bars (Dec 2021 to Dec 2026), back-adjusted at contract rolls,
daily candles 18:00-17:00 New York. Only clean (never touched) daily FVGs, first tap only.
"Drawdown" = how far price moves against the entry.

| Folder | Section | What it holds |
|---|---|---|
| 1.1_first_touch | 1.1 | First tap + reaction: how deep price goes into the gap before reacting (several reaction sizes), time from formation to tap |
| 1.1a_first_tap_day | 1.1 (earlier version) | Same FVGs, penetration measured over the rest of the tap day / session. Also holds the back-adjusted daily candles |
| 1.2_price_reaction | 1.2 | Run and drawdown from the touch price over 5m to 24h windows, end of session, before the far edge breaks; 10-300 pt thresholds |
| first_reaction_and_frequency | focus request | The first reaction leg off the tap (run, drawdown, timing) and setups per week / month / quarter |
| 1.3_entries | 1.3 | Limit entries from the gap edge to 100% deep: fill rate, missed trades, run and drawdown from each entry |
| 1.4_1.5_stops_targets | 1.4 + 1.5 | Every entry x stop x target combo with costs: win rate, expectancy, profit factor, account drawdown, train/test and year-by-year. all_trades.parquet has every simulated trade |
| test2_ifvg | Test 2 | Wait for a 1/3/5/15-minute inversion (IFVG) after the tap; models A/B/C/D with the same stop/target grid, compared to Test 1; trades given up per model |
| test2b_ifvg_stop_at_inversion | Test 2 rerun | 1m/3m/5m only, stop at the inverted FVG or the inversion swing (with buffers), vs the far-edge stop; results in $ and in R |
| test2.3_2.4_timing_liquidity | 2.3 + 2.4 | Confirmation windows (5-120 min, end of session, 24h) and liquidity targets (previous day, session, opposing daily FVG, daily swing) with the swing stop |
| test3_ict_models | Test 3 | 22 ICT entry models (exact rules in MODEL_DEFINITIONS.md) on 1m/3m/5m/15m after the tap, swing stop +5/+10, 2R/3R/session-liquidity targets; signal status per setup; all trades |
| test3_ict_models/combinations | Test 3 combos | Pairs of the best models: "A then B" (both must agree) and "A or B" (first one), same exits |
| section4_breakdowns | Section 4 | Statistics (not filters) for Test 1, the Test 2 benchmark, the best Test 3 models and the best combo: direction, gap size, gap age, entry depth, weekday, month, year, session, hour, RTH vs overnight tap, volatility, trend, news days. trades_with_features.csv has every trade with its labels |
| final_reports | 5-7 | Every Section 5 metric for all ~16,700 combinations (metrics_every_combination.csv), walk-forward, Reality Check and Deflated Sharpe (multiple testing), look-ahead truncation audit, overlapping-position check, report1-3.md, final_comparison_and_recommendations.md, trades of the shortlisted strategies. Every test's all_trades.parquet now also has per-trade drawdown, run and a same-minute stop+target flag |
| gap_failure_conditions | follow-up | Why gaps fail on the first tap: pierced (run through the far edge before a 50-pt bounce) and broke (daily close beyond the far edge within 5 days) rates by distance from all-time high, gap size, trend, approach speed, session, news, age |
| test_1m_entry | follow-up | 1-minute entries inside the 5m IFVG setup (1m FVG, 1m IFVG, 1m shift or CISD after a pullback into the 5m zone) with 5m-swing or 1m-pullback stops, session / previous-day / R targets, and gap-condition filters; every period checked |
| high_winrate | follow-up | Every combination ranked by win rate and longest losing streak (profitable after costs only), plus a new run of small targets (0.5R-1.5R, 10-50 pts) with the 5m swing stop and 1m entries |
| ltf_fvg_targets | follow-up | Nearest unmitigated 1m/5m/15m/1h FVG as the target (min 10 or 25 pts away) vs 0.5R, 1R and session high/low, on the 1m IFVG setup and the 5m-swing-stop 1m-entry setups |
| partial_profits | follow-up | Half off at 0.5R and a runner to 1R / 2R / session high-low / 1h FVG, with the runner stop left in place or moved to breakeven, vs all-out exits (2-contract position) |
| setup2_main_candidate | main candidate | Setup 2 with partials (1m IFVG, buy at once, stop far edge +20, half at 0.5R, breakeven, runner 2R): full metrics, risk per trade, monthly/yearly results and filter checks |
| mnq_prop_account | prop sizing | Setup 2 with partials on MNQ micros for a $2,500 max-loss / $1,500 daily-loss account: fixed-$ risk and fixed-micro sizing, stop caps, trailing vs static max-loss simulation, account breaks, time to profit levels |
| mnq_prop_account_150k/runner_targets | prop sizing | 150k plan: runner at 2R vs nearest untaken session high/low, closer/farther of the two, session if >= 1R (daily_fvg_mnq_runner_targets) |
| mnq_prop_account_150k/stop_buffer | prop sizing | 150k plan: stop at the gap's far edge vs 5/10/20 pts past it, targets moving with R or fixed (daily_fvg_mnq_stop_buffer) |
| mnq_50k_buffer_start | prop sizing | 50K account: ~$1,400 risk on the first trade(s) to build a buffer vs safe 2 micros, every start date, 12-month runs (daily_fvg_mnq_buffer_start) |
| mnq_prop_account_eod | prop sizing | Same, with an END-OF-DAY trailing $2,500 max loss (mnq_prop_account_150k: 150k account, $7,500 EOD trailing, $4,500 daily, 2-10 micros; run with arg 150k), with vs without the $1,500 daily limit, 2-4 micros, stop caps up to never skipping, max loss checked on closed trades only or with open-trade drawdown |

Re-create everything with `python -m backtester.studies.run_all_nq_daily_fvg`.
"""


def main() -> None:
    for mod in (daily_fvg_first_touch, daily_fvg_touch_reaction, daily_fvg_reaction,
                daily_fvg_first_reaction, daily_fvg_entries, daily_fvg_stops_targets, daily_fvg_ifvg, daily_fvg_ifvg_stops,
                daily_fvg_timing_liquidity, daily_fvg_ict_models, daily_fvg_ict_combos_breakdowns,
                daily_fvg_final_reports, daily_fvg_gap_failure, daily_fvg_1m_entry,
                daily_fvg_high_winrate, daily_fvg_ltf_fvg_targets,
                daily_fvg_partials, daily_fvg_setup2_focus,
                daily_fvg_mnq_prop, daily_fvg_mnq_eod):
        print("running", mod.__name__)
        mod.run()
    daily_fvg_write_reports.write()
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "README.md").write_text(INDEX, encoding="utf-8")


if __name__ == "__main__":
    main()
