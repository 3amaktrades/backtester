"""Run the open-reversal test and report in R.

    python -m strategies.run_cam_test                      # all data
    python -m strategies.run_cam_test 2022-01-01 2024-01-01

First run builds back-adjusted 1-minute files in data/bars/. Results: results/cam_open_reversal/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.engine.engine import Backtest, BacktestConfig, CostModel
from strategies.cam_open_reversal import CamOpenReversal

OUT = Path("results/cam_open_reversal")


def adjusted(symbol: str) -> pd.DataFrame:
    path = Path(f"data/bars/{symbol}_1m_adj.parquet")
    if not path.exists():
        bars, _ = back_adjust(load_bars(f"data/raw/{symbol}.v.0_ohlcv-1m"))
        path.parent.mkdir(parents=True, exist_ok=True)
        bars.to_parquet(path)
    return load_bars(path)


def break_even_r(t, bars: pd.DataFrame) -> float:
    """R if the stop had moved to entry after +1R (0 if price came back)."""
    w = bars.loc[t.entry_time:t.exit_time]
    long = t.side == "long"
    risk = abs(t.entry_price - t.initial_stop)
    reached = (w["high"] >= t.entry_price + risk) if long else (w["low"] <= t.entry_price - risk)
    if not reached.any():
        return t.r_multiple
    after = w.iloc[int(np.argmax(reached.to_numpy())) + 1:]
    back = (after["low"] <= t.entry_price) if long else (after["high"] >= t.entry_price)
    return 0.0 if back.any() else t.r_multiple


def line(name: str, r: pd.Series) -> str:
    if not len(r):
        return f"{name:<24} no trades"
    cum = r.cumsum()
    dd = (cum - cum.cummax().clip(lower=0)).min()
    return (f"{name:<24} trades {len(r):>4} | win {100 * (r > 0).mean():5.1f}% | "
            f"avg {r.mean():+.3f}R | total {r.sum():+7.1f}R | worst drop {dd:6.1f}R")


def main(start: str | None = None, end: str | None = None) -> None:
    nq = adjusted("NQ")
    adjusted("ES")
    if start:
        nq = nq[nq.index >= pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=12)]
    if end:
        nq = nq[nq.index < pd.Timestamp(end, tz="UTC")]
    cfg = BacktestConfig(symbol="MNQ", bar_interval="1min", force_flat_at="11:30",
                         costs=CostModel(commission_per_side=0.62, slippage_ticks=1))
    res = Backtest(CamOpenReversal(), nq, cfg).run()
    res.save(OUT)
    t = res.trades
    if t.empty:
        print("No trades.")
        return
    if start:
        t = t[t.entry_time >= pd.Timestamp(start, tz="UTC")]
    t = t.copy()
    risk = (t.entry_price - t.initial_stop).abs()
    t["r_net"] = t.net_pnl / (risk * 2.0 * t.qty)          # MNQ = $2 per point
    t["r_be"] = [break_even_r(x, nq) - (x.r_multiple - y) for x, y in zip(t.itertuples(), t.r_net)]
    t.to_csv(OUT / "trades_r.csv", index=False)

    out = [f"cam_open_reversal  {t.entry_time.min():%Y-%m-%d} to {t.entry_time.max():%Y-%m-%d}  (R after costs)",
           line("ALL", t.r_net), line("ALL, break-even at +1R", t.r_be)]
    for side in ("long", "short"):
        out.append(line(side, t.r_net[t.side == side]))
    for year, g in t.groupby(t.entry_time.dt.year):
        out.append(line(str(year), g.r_net))
    out.append("exits: " + ", ".join(f"{k} {v}" for k, v in t.exit_reason.value_counts().items()))
    out.append(f"median stop: {risk.median():.1f} points")
    text = "\n".join(out)
    (OUT / "summary_r.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(*sys.argv[1:3])
