"""The basic daily FVG idea on GOLD (GC futures, traded with MGC micros), compared with NQ / MNQ.

Same rules as the final NQ plan (bullish gap example: gold gap 2,000-2,010, price comes down into it from above):
  1. First tap of a clean daily FVG (price trades into 2,010 for the first time).
  2. Within 24h, a 1-minute candle closes above a bearish 1m FVG (1m IFVG). Buy at the next 1-minute open
     (+1 tick).
  3. Stop exactly at the gap's far edge (2,000). Say the entry is 2,008: risk 8 pts.
  4. Half the micros sell at 0.5R (2,012), then the stop moves to breakeven (2,008).
  5. The rest sell at 2R (2,024), or at breakeven, or after 20 trading days.
Sells are the mirror image. Overnight taps = Asia (18:00-24:00), London (00:00-07:00) and pre-market (07:00-09:30)
New York time, the same windows as NQ.

Gold contract values: tick 0.10. GC = $100 per point, MGC (micro) = $10 per point. Commission PLACEHOLDER $0.62/side
per micro (same as MNQ), 1 tick stop slippage, roll = extra round turn. Account test: the 150k plan (4 micros,
skip if the 4 micros would risk more than $3,500, $7,500 end-of-day trailing max loss checked with open-trade
drawdown, $4,500 daily limit).
R = result / risk, so gold and NQ can be compared fairly even though their dollar sizes differ.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_mnq_eod as eod
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs, first_touch
from backtester.studies.daily_fvg_ifvg import build_entries

R = Path("results/gc_daily_fvg")
NQ_TRADES = Path("results/nq_daily_fvg/mnq_prop_account_150k/stop_buffer/trades_buffer0_targets_move.csv")
GC_TICK, MGC_PT = 0.10, 10.0
MICROS, CAP = 4, 3500


class _Instrument:
    """Temporarily switch the shared study modules from NQ/MNQ values to gold/MGC values."""

    def __init__(self, tick, pt):
        self.new = {(st, "TICK"): tick, (mp, "SLIP"): tick, (mp, "PT"): pt, (eod, "PT"): pt}

    def __enter__(self):
        self.old = {k: getattr(*k) for k in self.new}
        for (mod, name), v in self.new.items():
            setattr(mod, name, v)

    def __exit__(self, *a):
        for (mod, name), v in self.old.items():
            setattr(mod, name, v)


def _streak(p, losing=True):
    s = b = 0
    for x in p:
        s = s + 1 if ((x <= 0) if losing else (x > 0)) else 0
        b = max(b, s)
    return b


def stats(T, span_m, name):
    """T: sized trades (pnl_usd, risk_usd, entry_time, exit_time). Plain-language summary row."""
    T = T.sort_values("exit_time")
    p = T.pnl_usd
    a = eod.account_eod(T, daily_limit=True, count_open=True, max_loss=7500.0, daily=4500.0, goal=7500)
    m = T.groupby(pd.to_datetime(T.exit_time).dt.to_period("M")).pnl_usd.sum()
    y = T.groupby(pd.to_datetime(T.exit_time).dt.year).pnl_usd.sum()
    return {"market": name, "trades": len(T), "trades_per_month": round(len(T) / span_m, 2),
            "green_pct": round(100 * (p > 0).mean(), 1), "full_stop_pct": round(100 * (T.leg1_pts < 0).mean(), 1),
            "avg_R_per_trade": round((p / T.risk_usd).mean(), 3), "usd_per_trade": round(p.mean(), 0),
            "usd_per_month": round(p.sum() / span_m, 0), "net_usd": round(p.sum(), 0),
            "longest_losing_streak": _streak(p), "longest_winning_streak": _streak(p, False),
            "median_risk_usd": round(T.risk_usd.median(), 0), "median_stop_pts": round(T.stop_pts.median(), 1),
            "biggest_loss_usd": round(p.min(), 0), "worst_dip_usd": a["worst_drawdown_usd"],
            "account_breaks": a["account_breaks"], "median_days_to_+7500": a["median_days_to_goal"],
            "green_months_pct": round(100 * (m > 0).mean(), 0),
            "years_profitable": f"{int((y > 0).sum())}/{len(y)}",
            **{f"usd_{k}": round(v, 0) for k, v in y.items()}}


def run(data_dir="data/raw/GC.v.0_ohlcv-1m", out_dir=R / "basic_idea_mgc", tick=GC_TICK, pt=MGC_PT,
        label="GOLD", micro="MGC") -> dict:
    """Any market: tick size, $ per point of the micro contract, and labels."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    span_m = (adj.index[-1] - adj.index[0]).days / 30.44
    with _Instrument(tick, pt):
        daily = build_daily(adj)
        fvgs = detect_daily_fvgs(daily)
        touches = first_touch(raw, adj, offset, daily, fvgs)
        touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
        touches.to_csv(out / "daily_fvgs_and_first_taps.csv", index=False)
        fills, status = build_entries(adj, daily, touches, tfs=[1], multi=[])
        status.to_csv(out / "entry_status_per_tap.csv", index=False)
        fills = fills[fills.level == "A_1m"].copy()
        fills.to_csv(out / "entries.csv", index=False)
        L = mp.legs(adj, raw, fills, buf=0)
        L.to_csv(out / "trade_legs_points.csv", index=False)
        night = L[L.touch_session.isin(mp.NIGHT)]
        T_night = mp.size_trades(night, CAP, fixed=(MICROS, CAP))
        T_all = mp.size_trades(L, CAP, fixed=(MICROS, CAP))
        T_night.to_csv(out / f"trades_overnight_4_{micro.lower()}.csv", index=False)
        T_all.to_csv(out / f"trades_all_taps_4_{micro.lower()}.csv", index=False)
        rows = [stats(T_night, span_m, f"{label} 4 {micro}, overnight taps"),
                stats(T_all, span_m, f"{label} 4 {micro}, all taps")]
        # also more micros on gold (same $3,500 cap) to see what the account can carry
        for k in (2, 6, 8):
            Tk = mp.size_trades(night, CAP, fixed=(k, CAP))
            if len(Tk):
                rows.append(stats(Tk, span_m, f"{label} {k} {micro}, overnight taps"))
    nq = pd.read_csv(NQ_TRADES, parse_dates=["entry_time", "exit_time"])
    rows.insert(0, stats(nq, span_m, "NQ 4 MNQ, overnight taps (final plan)"))
    G = pd.DataFrame(rows)
    G.to_csv(out / f"{label.lower()}_vs_nq.csv", index=False)
    funnel = pd.DataFrame({
        "step": ["daily FVGs found", "first tapped", "tapped overnight", "1m IFVG entry (all taps)",
                 "1m IFVG entry (overnight)", f"traded with 4 {micro} (risk <= $3,500, overnight)"],
        "count": [len(fvgs), int(touches.touched.sum()),
                  int(touches[touches.touched].touch_session.isin(mp.NIGHT).sum()), len(L), len(night), len(T_night)]})
    funnel.to_csv(out / "funnel.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write(f"# {label} ({micro}) vs NQ (MNQ): the basic daily FVG idea\n\n```\n" + __doc__ + "```\n\n")
        fh.write(f"## Funnel ({label})\n\n" + _md(funnel) + "\n\n## Gold vs NQ\n\n" + _md(G.T.reset_index()) + "\n")
    return {"G": G, "funnel": funnel}


if __name__ == "__main__":
    r = run()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(r["funnel"].to_string(index=False))
    print(r["G"].T.to_string())
