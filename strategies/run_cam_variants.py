"""Open reversal, test plan version: run a few objective versions of the judgement rules.

    python -m strategies.run_cam_variants

Results: results/cam_open_reversal/test_plan/  (one trades file per version + summary.md)
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from backtester.engine.engine import Backtest, BacktestConfig, CostModel
from strategies.cam_open_reversal import CamOpenReversal
from strategies.run_cam_test import adjusted, break_even_r

OUT = Path("results/cam_open_reversal/test_plan")

VARIANTS = {
    # name: (draw rule, build-up rule)
    "A_draw_1h_gap__buildup_either": ("h1_gap", "either"),
    "B_draw_1h_gap__buildup_cluster": ("h1_gap", "cluster"),
    "C_draw_prev_day__buildup_either": ("prev_day", "either"),
    "D_draw_prev_day__buildup_cluster": ("prev_day", "cluster"),
    "E_draw_nearest__buildup_either": ("nearest", "either"),
    "F_draw_nearest__buildup_cluster": ("nearest", "cluster"),
    "Z_no_draw_filter__buildup_either": ("off", "either"),
}


def run_one(name: str) -> str:
    draw, build = VARIANTS[name]
    nq = adjusted("NQ")
    strat = CamOpenReversal(draw_rule=draw, buildup=build)
    cfg = BacktestConfig(symbol="MNQ", bar_interval="1min", force_flat_at="11:30",
                         costs=CostModel(commission_per_side=0.62, slippage_ticks=1))
    t = Backtest(strat, nq, cfg).run().trades.copy()
    if not t.empty:
        risk = (t.entry_price - t.initial_stop).abs()
        t["stop_points"] = risk
        t["r_net"] = t.net_pnl / (risk * 2.0 * t.qty)          # MNQ = $2 per point
        t["r_be"] = [break_even_r(x, nq) - (x.r_multiple - y) for x, y in zip(t.itertuples(), t.r_net)]
    t.to_csv(OUT / f"trades_{name}.csv", index=False)
    return name


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    adjusted("NQ"), adjusted("ES")
    names = sys.argv[1:] or list(VARIANTS)
    with Pool(min(4, len(names))) as pool:
        for n in pool.imap_unordered(run_one, names):
            print("done", n, flush=True)
