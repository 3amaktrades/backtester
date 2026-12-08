"""50K instant account ($2,500 max loss trailing end of day, $1,500 daily limit): risk ~$1,400 on the first trade(s)
to build a buffer fast, vs the safe plan of always 2 micros.

Trade: setup 2, overnight taps, stop AT the gap's far edge, half the micros at 0.5R, stop to breakeven, rest to 2R
(targets measured from the real stop). Example: gap 18,000-18,100, buy 18,080, stop 18,000 (80 pts), half off at
18,120, runner 18,240. With $1,400 of risk and an 80-pt stop that is floor(1,400 / (80 x $2 + $1.24)) = 8 micros.

Rules tested (micros are always whole; 1 micro = all out at 0.5R):
  safe 2 micros           always 2 micros, skip if 2 micros risk > $1,500
  $1,400 first trade      first trade sized to ~$1,400 risk, then the safe plan
  $1,400 until +X         size to ~$1,400 risk until the account is up $X over its start, then the safe plan
                          (once reached it stays on the safe plan)
  $1,400 every trade      always ~$1,400 risk
Every rule is started on every trade in the 5 years (many random start dates) and run for 12 months or until the
account breaks. Account checks: end-of-day trailing floor (never locks), open-trade drawdown counted, daily limit
flattens a trade at -$1,500 for the day. Commission $0.62/side per micro (PLACEHOLDER).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies.daily_fvg_first_touch import _md
from backtester.studies.daily_fvg_mnq_eod import trading_day
from backtester.studies.daily_fvg_mnq_prop import COMM_RT, NIGHT, PT, R, legs

MAX_LOSS, DAILY, BIG, SAFE_CAP, HORIZON = 2500.0, 1500.0, 1400.0, 1500.0, 365


def micros_for(rule, risk1, buffer, n_done, reached):
    safe = 2 if 2 * risk1 <= SAFE_CAP else 0
    big = int(min(BIG // risk1, 20))
    if rule == "safe 2 micros":
        return safe
    if rule == "$1,400 first trade":
        return big if n_done == 0 else safe
    if rule.startswith("$1,400 until +"):
        return safe if reached else big
    return big                                   # $1,400 every trade


def pnl_for(r, n):
    k1, k2 = (1, 0) if n == 1 else (n // 2, n - n // 2)
    return (k1 * (r.leg1_pts * PT - COMM_RT - r.roll1 * (COMM_RT + 0.5))
            + k2 * (r.leg2_pts * PT - COMM_RT - r.roll2 * (COMM_RT + 0.5)))


def simulate(L, start, rule, x_goal=None):
    end_t = L.entry_time.iloc[start] + pd.Timedelta(days=HORIZON)
    bal = eod_peak = 0.0
    day, day_pnl, stopped = None, 0.0, False
    n_done, reached, first = 0, False, None
    days_to_2500, worst = None, 0.0
    for r in L.iloc[start:].itertuples(index=False):
        if r.entry_time > end_t:
            break
        d = trading_day(r.exit_time)
        if d != day:
            if day is not None:
                eod_peak = max(eod_peak, bal)
            day, day_pnl, stopped = d, 0.0, False
        if stopped:
            continue
        risk1 = r.stop_pts * PT + COMM_RT
        n = micros_for(rule, risk1, bal, n_done, reached)
        if n == 0:
            continue
        pnl = pnl_for(r, n)
        open_loss = r.open_dd_pts * PT * n + COMM_RT * n
        if day_pnl - open_loss <= -DAILY:
            pnl, open_loss, stopped = -DAILY - day_pnl, DAILY + day_pnl, True
        floor = eod_peak - MAX_LOSS
        low = min(bal - open_loss, bal + pnl)
        worst = max(worst, eod_peak - low)
        if first is None:
            first = pnl
        if low <= floor:
            return {"broke": True, "first_trade_lost": first < 0, "days_to_+2500": days_to_2500,
                    "net_usd": floor, "worst_dip": worst, "trades": n_done + 1}
        bal += pnl
        day_pnl += pnl
        n_done += 1
        if x_goal is not None and bal >= x_goal:
            reached = True
        if days_to_2500 is None and bal >= 2500:
            days_to_2500 = (r.exit_time - L.entry_time.iloc[start]).days
    return {"broke": False, "first_trade_lost": (first or 0) < 0, "days_to_+2500": days_to_2500,
            "net_usd": bal, "worst_dip": worst, "trades": n_done}


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir=R / "mnq_50k_buffer_start") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, _ = back_adjust(raw)
    fills = pd.read_csv(R / "ltf_fvg_targets/entries_with_fvg_targets.csv")
    fills = fills[(fills.setup == "S2") & fills.touch_session.isin(NIGHT)]
    L = legs(adj, raw, fills, buf=0).sort_values("entry_time").reset_index(drop=True)
    L.to_csv(out / "trade_legs_points.csv", index=False)
    last_start = L.entry_time.iloc[-1] - pd.Timedelta(days=HORIZON)
    starts = np.flatnonzero(L.entry_time <= last_start)
    rules = [("safe 2 micros", None), ("$1,400 first trade", None), ("$1,400 until +$1,000", 1000.0),
             ("$1,400 until +$2,500", 2500.0), ("$1,400 every trade", None)]
    rows, det = [], []
    for rule, x in rules:
        res = pd.DataFrame([simulate(L, s, rule, x) for s in starts])
        res.insert(0, "rule", rule)
        res.insert(1, "start", L.entry_time.iloc[starts].to_numpy())
        det.append(res)
        d = res["days_to_+2500"].dropna()
        rows.append({"rule": rule, "start_dates_tested": len(res),
                     "broke_within_12_months_pct": round(100 * res.broke.mean(), 1),
                     "first_trade_lost_pct": round(100 * res.first_trade_lost.mean(), 1),
                     "reached_+2500_pct": round(100 * res["days_to_+2500"].notna().mean(), 1),
                     "median_days_to_+2500": int(d.median()) if len(d) else None,
                     "median_12_month_result_usd": round(res.net_usd.median(), 0),
                     "avg_usd_per_month_if_not_broken": round(res[~res.broke].net_usd.mean() / 12, 0),
                     "median_worst_dip_usd": round(res.worst_dip.median(), 0)})
    G = pd.DataFrame(rows)
    G.to_csv(out / "rules.csv", index=False)
    pd.concat(det).to_csv(out / "every_start_date.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# 50K account: big first trade(s) to build a buffer vs safe 2 micros\n\n```\n" + __doc__ + "```\n\n"
                 + _md(G) + "\n")
    return {"G": G}


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    print(run()["G"].to_string(index=False))
