"""Test 2 rerun: stop at the inversion instead of past the daily gap's far edge.

Same setups and entry models as Test 2 (daily_fvg_ifvg), limited to 1m / 3m / 5m inversions
(the user's maximum is 5 minutes). Stops:
  ifvg_*   : just beyond the inverted lower-timeframe FVG (buys: below its bottom; sells:
             above its top) by 1 tick, 2, 5 or 10 pts. For Model D the higher timeframe's FVG.
  swing_*  : just beyond the extreme price between the tap and the inversion candle
             (buys: the lowest low; sells: the highest high), same buffers.
  far_edge_+5 / +20 : the earlier wide stop, kept for side-by-side comparison.
Targets, costs and the 2025-26 out-of-sample check are the same as 1.4/1.5.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs, first_touch
from backtester.studies.daily_fvg_ifvg import build_entries

TFS = [1, 3, 5]
MULTI = [(1, 5)]
BUFFERS = [st.TICK, 2, 5, 10]


def _b(b):
    return "1tick" if b == st.TICK else f"+{int(b)}"


STOPS = ([(f"ifvg_{_b(b)}", "ifvg", b) for b in BUFFERS] + [(f"swing_{_b(b)}", "swing", b) for b in BUFFERS]
         + [("far_edge_+5", "far", 5), ("far_edge_+20", "far", 20)])
MODEL_ORDER = [f"{a}_{m}m" for m in TFS for a in "ABC"] + ["D_A_1m+5m", "D_B_1m+5m"]
COLS = ["entry", "stop", "target", "trades", "trades_per_month", "win_rate_pct", "avg_win_usd", "avg_loss_usd",
        "expectancy_usd", "expectancy_pts", "profit_factor", "total_usd", "max_account_drawdown_usd",
        "max_losing_streak", "train_expectancy_usd", "test_expectancy_usd", "years_profitable", "worst_year_usd"]

DEFINITIONS = """## How this rerun works (simple)

- Same 305 first taps and the same inversion entries as Test 2, but only 1m, 3m and 5m inversions.
- New stop, right at the inversion:
  - ifvg: for a buy, just under the bottom of the inverted FVG; for a sell, just above its top.
    Buffers: 1 tick, 2, 5 or 10 pts.
  - swing: for a buy, just under the lowest price between the tap and the inversion candle; for a
    sell, just above the highest price. Same buffers.
  - far_edge_+5 / +20: the old wide stop past the daily gap, kept only to compare.
- Targets: fixed 10-300 pts or 0.5R-5R (R = your stop size). Costs: $2.50/side commission
  (PLACEHOLDER), 1 tick stop slippage, limits need 1 tick through, stop counted first if both are hit
  in the same minute, 20-day time exit.
- Train = trades before 2025, Test = 2025-2026.
- avg_R = average result per trade measured in units of the stop size (1R = what you risk). It compares
  tight and wide stops fairly, because a tighter stop lets you trade more contracts for the same risk.
  Very tight stops (under ~10 pts) look good in R but are unrealistic on NQ: a few ticks of extra
  slippage wipe them out.

"""


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir="results/nq_daily_fvg/test2b_ifvg_stop_at_inversion") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    touches = first_touch(raw, adj, offset, daily, detect_daily_fvgs(daily))
    touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
    setups = int(touches.touched.sum())
    fills, status = build_entries(adj, daily, touches, tfs=TFS, multi=MULTI)
    fills.to_csv(out_dir / "entries.csv", index=False)
    status.to_csv(out_dir / "entry_status_per_setup.csv", index=False)
    trades = st.simulate(adj, raw, fills, stops=STOPS)
    trades.to_parquet(out_dir / "all_trades.parquet", index=False)
    months = (adj.index[-1] - adj.index[0]).days / 30.44
    grid = st.summarize(trades, setups, months, 0, 0)
    grid.to_csv(out_dir / "all_combinations.csv", index=False)

    # stop size per model and stop type
    ss = trades.drop_duplicates(["fvg_id", "entry", "stop"]).groupby(["entry", "stop"]).stop_dist_pts \
        .describe(percentiles=[.25, .5, .75])[["count", "min", "25%", "50%", "75%", "max"]].round(1).reset_index()
    ss = ss[ss.stop.isin(["ifvg_1tick", "ifvg_+5", "swing_1tick", "swing_+5", "far_edge_+5"])]

    ok = grid[(grid.train_trades >= 40) & (grid.test_trades >= 15)]
    inv = ok[~ok.stop.str.startswith("far_edge")]
    best_per_model_stop = grid.loc[grid[grid.trades >= 40].groupby(["entry", "stop"]).expectancy_usd.idxmax()]
    best_per_model_stop = best_per_model_stop.assign(
        o=best_per_model_stop.entry.map({m: i for i, m in enumerate(MODEL_ORDER)})).sort_values(["o", "stop"])
    tables = {
        "best_inversion_stop_combos_chosen_on_train": inv.sort_values("train_expectancy_usd", ascending=False).head(30)[COLS],
        "robust_inversion_stop_every_year_profitable": inv[inv.all_years_profitable & (inv.test_expectancy_usd > 0)]
            .sort_values("total_usd", ascending=False).head(30)[COLS],
        "best_target_for_each_model_and_stop": best_per_model_stop[COLS],
        "stop_size_pts_by_model": ss,
    }
    # profit per unit of risk: R = trade P&L / stop size (fair across wide and tight stops)
    tr = trades.assign(R=trades.pnl_pts / trades.stop_dist_pts)
    rg = tr.groupby(["entry", "stop", "target"]).agg(trades=("R", "size"), avg_R=("R", "mean"),
                                                    median_stop_pts=("stop_dist_pts", "median"),
                                                    expectancy_usd=("pnl_usd", "mean")).reset_index()
    rg = rg[rg.trades >= 200].round(3)
    rg["family"] = rg.stop.str.split("_").str[0]
    tables["best_profit_per_risk_by_stop_family"] = rg.sort_values("avg_R", ascending=False)         .groupby("family").head(8).sort_values(["family", "avg_R"], ascending=[True, False])
    for tgt in ("1R", "2R", "3R"):
        x = grid[(grid.target == tgt) & grid.stop.isin(["ifvg_1tick", "ifvg_+5", "swing_+5", "far_edge_+5"])]
        x = x.assign(o=x.entry.map({m: i for i, m in enumerate(MODEL_ORDER)})).sort_values(["o", "stop"])
        tables[f"side_by_side_{tgt}"] = x[COLS]
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("# NQ daily FVG, Test 2 rerun: stop at the inversion (1m/3m/5m)\n\n")
        f.write(f"{setups} setups, {len(grid):,} combinations, {len(trades):,} simulated trades.\n\n")
        f.write(DEFINITIONS)
        for name, t in tables.items():
            t.to_csv(out_dir / f"{name}.csv", index=False)
            f.write(f"## {name}\n\n{_md(t)}\n\n")
    return {"grid": grid, "tables": tables, "trades": trades}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    for k, v in res["tables"].items():
        print(f"\n== {k} ==")
        print(v.head(40).to_string(index=False))
