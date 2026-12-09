"""MNQ setup 2 with partials on an instant account: $2,500 max loss that trails END OF DAY, with vs without the
$1,500 daily loss limit.

Same trades as daily_fvg_mnq_prop (overnight taps only, setup 2, 1 micro off at 0.5R then breakeven, the rest to 2R),
always the same number of micros, skipping trades whose stop would risk more than the cap.

Account rules:
  End-of-day trailing max loss: the floor is (highest END-OF-DAY balance so far - $2,500). It never locks (worst
  case). The balance is checked against the floor during the day, two ways:
    "closed"  only when a trade closes;
    "open"    also at the trade's worst moment while it is open (worst open drawdown x micros; a bit pessimistic
              because after the first micro is sold only the runner is left, at breakeven).
  Daily loss limit $1,500 (when on): counts the open loss too. If today's closed P&L plus the open loss of the trade
  reaches -$1,500, the trade is closed there and no more trades that day. Off = no daily limit at all.
  A trading day runs 18:00-17:00 New York. After a break a fresh account starts with the next trade.
Costs: $0.62 per side per micro (PLACEHOLDER), 1 tick stop slippage, roll = extra round turn.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies.daily_fvg_first_touch import _md
from backtester.studies.daily_fvg_mnq_prop import COMM_RT, NIGHT, PT, R, legs, size_trades

MAX_LOSS, DAILY = 2500.0, 1500.0


def trading_day(ts):
    return (ts + pd.Timedelta(hours=6)).date()


def account_eod(T, daily_limit=True, count_open=True, max_loss=MAX_LOSS, daily=DAILY, goal=2500):
    T = T.sort_values("exit_time").reset_index(drop=True)
    bal = eod_peak = start_bal = 0.0
    start_t = T.entry_time.iloc[0]
    day, day_pnl, stopped = None, 0.0, False
    breaks, reach, hit = [], [], False
    pnls, limit_hits, worst_dd, max_bal = [], 0, 0.0, 0.0
    for r in T.itertuples(index=False):
        d = trading_day(r.exit_time)
        if d != day:
            if day is not None:
                eod_peak = max(eod_peak, bal)            # floor moves up only at the end of a day
            day, day_pnl, stopped = d, 0.0, False
        if stopped:
            continue
        floor = eod_peak - max_loss
        pnl = r.pnl_usd
        open_loss = r.open_dd_pts * getattr(r, "pt", PT) * r.micros + COMM_RT * r.micros   # pt column = mixed markets
        if daily_limit and day_pnl - open_loss <= -daily:
            pnl = -daily - day_pnl                       # flattened at the daily limit
            open_loss = -pnl
            limit_hits += 1
            stopped = True
        worst_point = min(bal - (open_loss if count_open else 0.0), bal + pnl)
        worst_dd = max(worst_dd, max_bal - worst_point)
        if worst_point <= floor:
            breaks.append(str(r.exit_time.date()))
            pnls.append(floor - bal)                     # flattened at the floor
            bal = floor
            start_bal = eod_peak = max_bal = bal
            start_t, hit, day_pnl, stopped = r.exit_time, False, 0.0, True
            continue
        bal += pnl
        day_pnl += pnl
        pnls.append(pnl)
        max_bal = max(max_bal, bal)
    # how long to be up `goal` starting on any trade (closed P&L, ignoring breaks)
    t, c = T.entry_time.to_numpy(), np.r_[0, np.cumsum(T.pnl_usd.to_numpy())]
    for i in range(len(T)):
        j = np.flatnonzero(c[i + 1:] - c[i] >= goal)
        if len(j):
            reach.append((T.exit_time.iloc[i + j[0]] - t[i]).days)
    return {"account_breaks": len(breaks), "break_dates": ", ".join(breaks), "daily_limit_hits": limit_hits,
            "net_usd": round(sum(pnls), 0), "worst_drawdown_usd": round(worst_dd, 0),
            "median_days_to_goal": int(np.median(reach)) if reach else None}


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir=R / "mnq_prop_account_eod", max_loss=MAX_LOSS, daily=DAILY,
        micros=(2, 3, 4), caps=(1000, 1500, 2000, 2500, 100000), goal=2500) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, _ = back_adjust(raw)
    span_m = (adj.index[-1] - adj.index[0]).days / 30.44
    fills = pd.read_csv(R / "ltf_fvg_targets/entries_with_fvg_targets.csv")
    L = legs(adj, raw, fills[fills.setup == "S2"])
    L.to_csv(out / "trade_legs_points.csv", index=False)
    base = L[L.touch_session.isin(NIGHT)]
    rows = []
    for k in micros:
        for cap in caps:
            T = size_trades(base, cap, fixed=(k, cap))
            if T.empty:
                continue
            T.to_csv(out / f"trades_{k}_micros_cap{cap}.csv", index=False)
            for dl in (True, False):
                for co in (False, True):
                    a = account_eod(T, daily_limit=dl, count_open=co, max_loss=max_loss, daily=daily, goal=goal)
                    rows.append({"micros": k, "skip_if_risk_over_usd": cap if cap < 100000 else "never skip",
                                 "daily_limit": f"${daily:,.0f}" if dl else "none",
                                 "max_loss_checked": "open trades too" if co else "closed trades only",
                                 "trades": len(T), "trades_per_month": round(len(T) / span_m, 2),
                                 "green_pct": round(100 * (T.pnl_usd > 0).mean(), 1),
                                 "biggest_risk_usd": round(T.risk_usd.max(), 0),
                                 "usd_per_month": round(a["net_usd"] / span_m, 0), **a})
    G = pd.DataFrame(rows)
    G.to_csv(out / "eod_plans.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write(f"# MNQ account: end-of-day trailing ${max_loss:,.0f} max loss, with vs without the ${daily:,.0f}"
                 f" daily limit (goal +${goal:,.0f})\n\n```\n"
                 + __doc__ + "```\n\n" + _md(G) + "\n")
    return {"G": G}


def run_150k():
    """150k account: $7,500 end-of-day trailing max loss, $4,500 daily limit."""
    return run(out_dir=R / "mnq_prop_account_150k", max_loss=7500.0, daily=4500.0, micros=(2, 4, 6, 8, 10),
               caps=(1500, 2500, 3500, 4500, 6000, 100000), goal=7500)


if __name__ == "__main__":
    import sys
    r = run_150k() if "150k" in sys.argv else run()
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 200)
    print(r["G"].drop(columns=["break_dates"]).to_string(index=False))
