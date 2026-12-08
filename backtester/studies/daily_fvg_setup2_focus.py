"""Main candidate: setup 2 with partials, full metrics and filter checks (NQ daily FVG first tap).

Rules (bullish gap 18,000-18,100; bearish is the mirror):
  1. First tap of a clean daily FVG (price trades into 18,100 for the first time).
  2. Within 24h of the tap: a 1-minute candle closes above a bearish 1m FVG (formed from 4h before the tap on,
     not closed through before the tap) = 1m IFVG.
  3. Buy 2 contracts at the next 1m open (+1 tick slippage).
  4. Stop: 20 pts below the gap's far edge (17,980).
  5. Contract 1 sells at 0.5R (half the risk above the entry). Then contract 2's stop moves to the entry (breakeven).
  6. Contract 2 sells at 2R, or at breakeven, or after 20 trading days.
Filters (statistics found earlier) are tested one at a time; trades are only removed, never changed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_final_reports import metrics
from backtester.studies.daily_fvg_first_touch import _md, build_daily

R = Path("results/nq_daily_fvg")
PLAN = "half_0.5R_runner_2R_BE"
EVENTS = Path(__file__).parent / "data" / "us_high_impact_events.csv"


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir=R / "setup2_main_candidate") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, _ = back_adjust(raw)
    daily = build_daily(adj)
    span = (adj.index[-1] - adj.index[0]).days
    t = pd.read_parquet(R / "partial_profits/all_trades.parquet")
    t = t[(t.setup == "S2") & (t.plan == PLAN)].copy()
    t["risk_pts_per_contract"] = t.stop_dist_pts / 2
    t["risk_usd_2_contracts"] = t.stop_dist_pts * st.POINT_VALUE
    cond = pd.read_csv(R / "gap_failure_conditions/taps_with_conditions.csv")
    t = t.merge(cond[["fvg_id", "gap_size_vs_atr", "pct_below_ATH", "touch_session", "trend", "direction",
                      "size_pts"]], on="fvg_id", how="left")
    ev = pd.read_csv(EVENTS, comment="#")
    fomc = set(ev[ev.event == "FOMC"].date)
    anyev = set(ev.date)
    d = pd.to_datetime(t.entry_time).dt.strftime("%Y-%m-%d")
    t["fomc_day"] = d.isin(fomc)
    t["news_day"] = d.isin(anyev)
    t.to_csv(out / "trades.csv", index=False)

    base = metrics(t, span, len(daily), 305, 305.0)
    base["ends_green_pct"] = round(100 * (t.pnl_usd > 0).mean(), 1)
    base["outcomes"] = t.outcome.value_counts().to_dict()
    stop = t.risk_pts_per_contract.describe(percentiles=[.25, .5, .75]).round(1)
    stop_usd = (t.risk_pts_per_contract * st.POINT_VALUE).describe(percentiles=[.25, .5, .75]).round(0)
    et = pd.to_datetime(t.entry_time)
    monthly = t.groupby(et.dt.to_period("M")).pnl_usd.agg(trades="size", pnl_usd="sum").reset_index()
    yearly = t.groupby(et.dt.year).agg(trades=("pnl_usd", "size"), pnl_usd=("pnl_usd", "sum"),
                                       green_pct=("pnl_usd", lambda x: round(100 * (x > 0).mean(), 1))).reset_index()
    monthly.to_csv(out / "monthly.csv", index=False)
    yearly.to_csv(out / "yearly.csv", index=False)

    night = ~t.touch_session.isin(["ny_am", "ny_lunch", "ny_pm"])
    filters = {
        "none (all trades)": np.ones(len(t), bool),
        "no small gaps": t.gap_size_vs_atr != "small gap",
        "only big gaps": t.gap_size_vs_atr == "big gap",
        "overnight tap only (Asia/London/premarket)": night,
        "NY tap only (09:30-17:00)": ~night,
        "not within 3% of all-time high": t.pct_below_ATH > 3,
        "skip FOMC days": ~t.fomc_day,
        "skip CPI/NFP/FOMC days": ~t.news_day,
        "skip trend same way as gap": t.trend != "trend same way as gap",
        "no small gaps + overnight tap": (t.gap_size_vs_atr != "small gap") & night,
        "no small gaps + skip FOMC": (t.gap_size_vs_atr != "small gap") & ~t.fomc_day,
    }
    rows = []
    for name, m in filters.items():
        g = t[np.asarray(m)]
        mm = metrics(g, span, len(daily), 305, 305.0)
        rows.append({"filter": name, "trades": mm["trades"], "trades_per_month": mm["trades_per_month"],
                     "ends_green_pct": round(100 * (g.pnl_usd > 0).mean(), 1),
                     "max_consecutive_losses": mm["max_consecutive_losses"], "expectancy_usd": mm["expectancy_usd"],
                     "monthly_expectancy_usd": mm["monthly_expectancy_usd"], "net_profit_usd": mm["net_profit_usd"],
                     "max_drawdown_usd": mm["max_drawdown_usd"], "profit_factor": mm["profit_factor"],
                     "median_risk_pts": round(g.risk_pts_per_contract.median(), 0),
                     "insample_expectancy_usd": mm["insample_expectancy_usd"],
                     "validation_expectancy_usd": mm["validation_expectancy_usd"],
                     "oos_expectancy_usd": mm["oos_expectancy_usd"], "years_profitable": mm["years_profitable"],
                     "profitable_months_pct": mm["profitable_months_pct"]})
    F = pd.DataFrame(rows)
    F.to_csv(out / "filters.csv", index=False)
    pd.Series({k: v for k, v in base.items()}).to_csv(out / "full_metrics.csv")
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Main candidate: setup 2 with partials\n\n```\n" + __doc__ + "```\n\n")
        fh.write("All $ are for the 2-contract position after costs ($2.50/side commission PLACEHOLDER).\n\n")
        fh.write("## Full metrics\n\n" + _md(pd.Series(base).astype(str).rename("value").reset_index()) + "\n\n")
        fh.write("## Risk per contract (points)\n\n" + _md(stop.rename("pts").reset_index()) + "\n\n")
        fh.write("## Risk per contract ($)\n\n" + _md(stop_usd.rename("usd").reset_index()) + "\n\n")
        fh.write("## Yearly\n\n" + _md(yearly) + "\n\n## Filters (one at a time)\n\n" + _md(F) + "\n\n")
        fh.write("## Monthly\n\n" + _md(monthly.astype({"entry_time": str})) + "\n")
    return {"base": base, "stop": stop, "stop_usd": stop_usd, "yearly": yearly, "F": F, "monthly": monthly}


if __name__ == "__main__":
    r = run()
    pd.set_option("display.width", 300)
    for k, v in r["base"].items():
        print(k, v)
    print(r["stop"], r["stop_usd"], r["yearly"], sep="\n")
    print(r["F"].to_string(index=False))
