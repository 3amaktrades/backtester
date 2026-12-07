"""Section 7: write Report 1-3 and the final comparison from the files made by daily_fvg_final_reports."""
from __future__ import annotations

import pandas as pd

from backtester.studies.daily_fvg_final_reports import OUT, __doc__ as METRIC_DOC
from backtester.studies.daily_fvg_first_touch import _md as _md0


def _md(df):
    """Markdown table; '|' inside names would break the table, so show it as '/'."""
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object or str(df[c].dtype).startswith("str"):
            df[c] = df[c].astype(str).str.replace("|", "/", regex=False)
    return _md0(df)

KEY = ["strategy", "trades", "win_rate_pct", "avg_realized_rr", "avg_R", "avg_R_ci_low", "avg_R_ci_high",
       "expectancy_usd", "profit_factor", "net_profit_usd", "trades_per_month", "monthly_expectancy_usd",
       "max_drawdown_usd", "max_drawdown_R", "max_consecutive_losses", "profitable_months_pct", "years_profitable",
       "insample_avg_R", "validation_avg_R", "oos_avg_R", "deflated_sharpe_prob"]
REPORTS = {1: "Report 1: daily FVG first touch, no confirmation (Test 1)",
           2: "Report 2: daily FVG + lower-timeframe inversion (IFVG) confirmation (Test 2, 2b, 2.3/2.4)",
           3: "Report 3: daily FVG + individual ICT entry models and pairs (Test 3)"}
NOTES = {
    1: "Limit order at a level inside the gap from the first tap (edge, 5-40 pts, 25-100%), every stop and target "
       "in the 1.4/1.5 grid. No lower-timeframe confirmation.",
    2: "Wait for a 1m/3m/5m (and 15m in the first run) close through an opposing lower-timeframe FVG after the tap. "
       "Entries A market / B retest / C midpoint / D two timeframes; far-edge, fixed, inversion and swing stops; "
       "R, fixed-point and liquidity targets; confirmation time windows.",
    3: "22 ICT models on 1m/3m/5m/15m with the swing stop (+5/+10) and 2R/3R/session-liquidity targets, plus "
       "pairs of the best models (A then B = both agree; A or B = first one).",
}


def write() -> None:
    M = pd.read_csv(OUT / "metrics_every_combination.csv")
    S = pd.read_csv(OUT / "shortlist_all_metrics.csv")
    RANK = pd.read_csv(OUT / "final_ranking.csv")
    RC = pd.read_csv(OUT / "multiple_testing_reality_check.csv")
    WF = pd.read_csv(OUT / "walk_forward_results.csv")
    WFP = pd.read_csv(OUT / "walk_forward_picks_per_year.csv")
    LA = pd.read_csv(OUT / "lookahead_truncation_audit.csv")
    OV = pd.read_csv(OUT / "shortlist_all_metrics.csv")[["family", "strategy", "max_open_at_once", "skipped_overlaps",
                                                          "avg_R_one_at_a_time", "net_usd_one_at_a_time"]]
    CI = pd.read_csv(OUT / "counts_and_integrity_flags.csv", index_col=0).iloc[:, 0]

    for rep, title in REPORTS.items():
        m = M[M.report == rep]
        ok = m[m.trades >= 100]
        with open(OUT / f"report{rep}.md", "w", encoding="utf-8") as f:
            f.write(f"# {title}\n\n{NOTES[rep]}\n\n")
            f.write(f"- Combinations tested: {len(m):,} (families: {', '.join(m.family.unique())}).\n")
            f.write(f"- Rejected for too few trades (<30): {(m.trades < 30).sum()}; small samples (30-99): "
                    f"{((m.trades >= 30) & (m.trades < 100)).sum()}.\n")
            f.write(f"- Combos whose whole 95% range of avg R is above zero (100+ trades): "
                    f"{(ok.avg_R_ci_low > 0).sum()} of {len(ok)}.\n")
            f.write(f"- Profitable in-sample (2021-23), validation (2024) AND out-of-sample (2025-26), 100+ trades: "
                    f"{((ok.insample_avg_R > 0) & (ok.validation_avg_R > 0) & (ok.oos_avg_R > 0)).sum()}.\n\n")
            f.write("## Best 15 by balance (pessimistic R per month = low end of avg R range x trades per month), "
                    "100+ trades\n\n")
            f.write(_md(ok.sort_values("balance_score", ascending=False).head(15)[KEY + ["family"]]) + "\n\n")
            f.write("## Best in this report for each goal (100+ trades)\n\n")
            rows = []
            for lab, col, asc in [("Highest win rate", "win_rate_pct", False), ("Highest realized RR", "avg_realized_rr", False),
                                  ("Most trades", "trades_per_month", False), ("Highest expectancy (R)", "avg_R", False),
                                  ("Highest monthly $", "monthly_expectancy_usd", False),
                                  ("Lowest drawdown (R)", "max_drawdown_R", True)]:
                r = ok.sort_values(col, ascending=asc).iloc[0]
                rows.append({"goal": lab, "strategy": r.strategy, "value": r[col], "trades": r.trades,
                             "avg_R": r.avg_R, "oos_avg_R": r.oos_avg_R})
            f.write(_md(pd.DataFrame(rows)) + "\n\n")
            f.write("## Honesty checks\n\n")
            f.write("Walk-forward (each year, use only the combo that was best on all EARLIER years, then trade "
                    "it in that year):\n\n" + _md(WF[WF.report == rep]) + "\n\n")
            fams = m.family.unique()
            f.write("Which combo the walk-forward picked each year:\n\n" + _md(WFP[WFP.family.isin(fams)]) + "\n\n")
            f.write("White's Reality Check (is the best combo better than what luck would give after testing this "
                    "many?):\n\n" + _md(RC[RC.report == rep]) + "\n\n")
        print("wrote report", rep)

    with open(OUT / "final_comparison_and_recommendations.md", "w", encoding="utf-8") as f:
        f.write("# Final comparison and recommendations (NQ, first touch of a clean daily FVG)\n\n")
        f.write("```\n" + METRIC_DOC + "```\n\n")
        f.write("## Counts\n\n" + _md(CI.rename("value").reset_index().rename(columns={"index": "item"})) + "\n\n")
        f.write("## Shortlist (best 5 per report by balance + the 5m IFVG benchmark)\n\n"
                "Rule to make the shortlist: 100+ trades, profitable in-sample and out-of-sample, "
                "profitable in at least 4 of 5 years, one per entry model.\n\n")
        f.write(_md(S[["report"] + KEY + ["same_minute_flagged_pct", "avg_trade_drawdown_pts", "avg_trade_run_pts",
                                          "median_duration_hours", "avg_days_between_trades"]]) + "\n\n")
        f.write("## Ranking by each goal\n\n" + _md(RANK) + "\n\n")
        f.write("## Overlapping positions (several gaps active at once)\n\n" + _md(OV) + "\n\n")
        f.write("## Look-ahead audit (signals re-found with the future cut off)\n\n" + _md(LA) + "\n\n")
        f.write("## Multiple-testing summary\n\n" + _md(RC) + "\n\n")
        f.write(RECOMMEND)
    print("wrote final")


RECOMMEND = """## Recommendations

Nothing passed the strict multiple-testing bar (Reality Check p < 0.05, Deflated Sharpe > 95%). After trying
~16,700 combinations, any single winner could partly be luck. The strategies below are the ones that held up
on every honest check we have (positive in-sample, validation and out-of-sample, 5/5 years, confidence range
above zero). Treat them as candidates for forward testing on a sim account, not as proven edges.

### 1. Volume imbalance, then 5m IFVG (best overall)

All steps are for a BULLISH daily gap (buys). Bearish gaps are the exact mirror (sells).

- **Daily gap:** a daily candle (18:00-17:00 New York) whose low is above the high of the candle two days
  earlier. It is confirmed when that third candle closes at 17:00. It must never have been touched since.
- **Tap:** the first 1-minute candle that trades into the gap. Only this first tap counts.
- **Watch window:** 24 hours from the tap. It ends early if a daily candle closes below the gap's far edge.
- **Confirmation 1, volume imbalance (5m):** after the tap, two up-close 5-minute candles in a row, with the
  second one opening above the first one's close.
- **Confirmation 2, inversion (5m):** a 5-minute candle closes above the top of a bearish 5-minute FVG. That
  FVG can have formed any time from 4 hours before the tap onwards, but must not have been closed
  through before the tap.
  Confirmation 1 must happen before this candle closes, or on the same candle.
- **Entry:** a buy limit at the top of the inverted 5m FVG, placed when the inversion candle closes. It needs
  1 tick through to fill. Cancel it if price trades below the lowest low since the tap before it fills.
- **Stop:** the lowest low from the tap to the inversion candle, minus 10 pts.
- **Target:** the nearest session high that has not been taken yet, from the most recent completed Asia
  (18:00-00:00), London (00:00-07:00) and New York (09:30-16:00) sessions. It must be at least 10 pts above
  the entry. If there is no such high, skip the trade.
- **Time exit:** close the trade if neither stop nor target is hit within 20 trading days.

### 2. 5m IFVG alone (the benchmark: more trades, smaller edge)

Same as #1 without the volume-imbalance step.

### 3. 5m IFVG midpoint entry, target the previous day's high

This is an alternative target with a higher reward but more losing streaks. Entry is at the 50% level (CE)
of the inverted 5m FVG, with the same swing stop +10. The target is the previous day's high (low for sells),
if it has not been taken yet.

### Not recommended

- **Direct limit entries in the gap without confirmation (Report 1):** every combination's confidence range
  for avg R includes zero. The walk-forward was profitable in only 1 of 4 years, and it needs the wide
  far-edge stop.
- **Very small fixed stops (10 pts or less):** they look great in R, but they make about $140 a trade, run up
  to 33 losses in a row, and a few ticks of extra slippage would wipe them out.
- **Single ICT models on their own:** the walk-forward picks lost money (0 of 4 years). FVG, BPR, CE and PO3
  are similar to the IFVG at best. SMT, Silver Bullet, OB, Unicorn and Turtle Soup on 1m-5m are weak.
"""

if __name__ == "__main__":
    write()
