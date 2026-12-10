"""Setup 2 with partials on MNQ micros, sized for a $2,500 max-loss / $1,500 daily-loss instant prop account.

Trade (bullish gap 18,000-18,100; bearish mirrored): first tap, 1m IFVG close -> buy at the next 1m open, stop 20 pts
past the gap's far edge, half the micros sell at 0.5R, stop moves to breakeven, the rest sell at 2R (or breakeven,
or after 20 trading days). Only overnight taps (Asia 18-00, London 00-07, pre-market 07-09:30 NY) unless noted.

Sizing: risk budget B dollars per trade. Stop per micro = stop pts x $2. Micros = floor(B / stop per micro), capped
at MAX_MICROS. With 2+ micros: half (rounded down) at 0.5R, the rest run. With 1 micro: either skip the trade or
take it all-out at 0.5R (no partial). Trades whose stop is bigger than the budget for 1 micro are skipped.

Costs (MNQ, PLACEHOLDER until you give your broker's rate): $0.62 per side per micro ($1.24 round turn), 1 tick
($0.50) stop slippage, +1 round turn + 1 tick when a trade is held through a contract roll.

Account rules simulated over Dec 2021-Dec 2026 (P&L booked when the whole position is closed):
  max loss $2,500 - "trailing": the floor follows the highest closed balance (worst case, never locks);
                    "static": the floor stays at start - $2,500.
  daily loss $1,500: no trade may risk more than this (always true here) and trading stops for the day after
                    -$1,500 realized.
When an account breaks, a new one starts on the next trade. Reported: breaks, worst drawdown, $ per month, and
how long a fresh account takes to be up $1,000 / $2,500 / $5,000.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_first_touch import _md

R = Path("results/nq_daily_fvg")
PT = 2.0                    # MNQ $ per point
COMM_RT = 1.24              # $ per micro round turn (placeholder)
SLIP = 0.25                 # stop slippage, points
MAX_MICROS = 20
MAX_LOSS, DAILY = 2500.0, 1500.0
NIGHT = {"asia", "london", "ny_premarket"}


def legs(adj, raw, fills, runner=None, buf=20.0, target_buf=None, breakeven=True):
    """Gross points per micro for leg 1 (0.5R) and leg 2 (runner 2R, breakeven after leg 1).

    runner(fr, E, dist) -> runner target price (same long frame as fr.entry); default 2R.
    buf: stop distance past the gap's far edge. target_buf: if given, the 0.5R / 2R targets are measured from a stop
    that far past the edge instead (keeps the targets fixed while the real stop moves).
    breakeven: move the runner's stop to the entry after leg 1 (False = keep the original stop)."""
    o, h, l, c = (adj[x].to_numpy() for x in ("open", "high", "low", "close"))
    inst = raw["instrument_id"].to_numpy()
    t_ns = adj.index.asi8
    rows = []
    for fr in fills.itertuples(index=False):
        E = fr.entry
        dist = E - fr.far + buf
        tdist = dist if target_buf is None else E - fr.far + target_buf
        if dist <= 0 or tdist <= 0:
            continue
        S, T1, T2 = E - dist, E + 0.5 * tdist, E + 2 * tdist
        if runner is not None:
            T2 = runner(fr, E, tdist)
        f, cap = fr.fill_bar, fr.cap
        L, H, O, C = (l, h, o, c) if fr.sgn == 1 else (-h, -l, -o, -c)
        Ls, Hs, Os = L[f:cap], H[f:cap].copy(), O[f:cap]
        Hs[0] = -np.inf
        n = len(Ls)

        def first(m):
            i = np.flatnonzero(m)
            return int(i[0]) if len(i) else None

        def spx(j, lvl):
            return (min(lvl, Os[j]) if j > 0 else lvl) - SLIP

        si, pi, ti = first(Ls <= S), first(Hs >= T1 + st.TICK), first(Hs >= T2 + st.TICK)
        if si is not None and (pi is None or si <= pi):
            g1 = g2 = spx(si, S) - E
            j1 = j2 = si
        elif pi is None:
            g1 = g2 = C[f + n - 1] - E
            j1 = j2 = n - 1
        else:
            g1, j1 = T1 - E, pi
            R2 = E if breakeven else S
            b = first(Ls[pi + 1:] <= R2)
            b = None if b is None else pi + 1 + b
            if b is not None and (ti is None or b <= ti):
                g2, j2 = spx(b, R2) - E, b
            elif ti is not None:
                g2, j2 = T2 - E, ti
            else:
                g2, j2 = C[f + n - 1] - E, n - 1
        ts = lambda j: pd.Timestamp(t_ns[f + j], tz="UTC").tz_convert("America/New_York").tz_localize(None)
        rows.append({"fvg_id": fr.fvg_id, "touch_session": fr.touch_session, "stop_pts": dist,
                     "entry_time": ts(0), "exit1_time": ts(j1), "exit_time": ts(max(j1, j2)),
                     "leg1_pts": g1, "leg2_pts": g2, "runner_target_R": (T2 - E) / tdist,
                     "open_dd_pts": float(min(max(E - Ls[:max(j1, j2) + 1].min(), 0.0), dist + SLIP)),
                     "roll1": int(inst[f + j1] != inst[f]),
                     "roll2": int(inst[f + j2] != inst[f])})
    return pd.DataFrame(rows)


def size_trades(L, budget, one_micro="skip", fixed=None):
    """fixed=(micros, max_risk_usd): always trade that many micros, skip trades whose risk is above the cap."""
    out = []
    for r in L.itertuples(index=False):
        risk1 = r.stop_pts * PT + COMM_RT
        if fixed:
            n = fixed[0] if fixed[0] * risk1 <= fixed[1] else 0
        else:
            n = int(min(budget // risk1, MAX_MICROS))
        if n == 0 or (n == 1 and one_micro == "skip"):
            continue
        if n == 1:
            k1, k2 = 1, 0
        else:
            k1 = n // 2
            k2 = n - k1
        pnl = (k1 * (r.leg1_pts * PT - COMM_RT - r.roll1 * (COMM_RT + 0.5))
               + k2 * (r.leg2_pts * PT - COMM_RT - r.roll2 * (COMM_RT + 0.5)))
        out.append({**r._asdict(), "micros": n, "risk_usd": round(n * risk1, 2), "pnl_usd": round(pnl, 2)})
    return pd.DataFrame(out)


def account(T, mode):
    """Run the prop-account rules over the trades in exit order."""
    T = T.sort_values("exit_time").reset_index(drop=True)
    starts, breaks, reach = [0], [], {1000: [], 2500: [], 5000: []}
    bal = peak = 0.0
    start_bal, start_t = 0.0, T.entry_time.iloc[0] if len(T) else None
    hit = {k: False for k in reach}
    day, day_pnl = None, 0.0
    worst_dd = 0.0
    eq = []
    for i, r in T.iterrows():
        d = r.exit_time.date()
        if d != day:
            day, day_pnl = d, 0.0
        if day_pnl <= -DAILY:
            continue                                      # done for the day
        bal += r.pnl_usd
        day_pnl += r.pnl_usd
        eq.append((r.exit_time, bal))
        floor = (peak if mode == "trailing" else start_bal) - MAX_LOSS
        worst_dd = max(worst_dd, max(peak, start_bal) - bal)
        for k in reach:
            if not hit[k] and bal - start_bal >= k:
                hit[k] = True
                reach[k].append((r.exit_time - start_t).days)
        if bal <= floor:
            breaks.append(r.exit_time)
            start_bal = peak = bal
            start_t = r.exit_time
            hit = {k: False for k in reach}
            continue
        peak = max(peak, bal)
    return {"account_breaks": len(breaks), "break_dates": [str(b.date()) for b in breaks],
            "net_usd": round(bal, 0), "worst_drawdown_usd": round(worst_dd, 0),
            **{f"median_days_to_+{k}": (int(np.median(v)) if v else None) for k, v in reach.items()},
            **{f"times_reached_+{k}": len(v) for k, v in reach.items()}}


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir=R / "mnq_prop_account") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, _ = back_adjust(raw)
    span_m = (adj.index[-1] - adj.index[0]).days / 30.44
    fills = pd.read_csv(R / "ltf_fvg_targets/entries_with_fvg_targets.csv")
    fills = fills[fills.setup == "S2"]
    L = legs(adj, raw, fills)
    L.to_csv(out / "trade_legs_points.csv", index=False)
    rows, keep = [], {}
    for scope in ("overnight taps", "all taps"):
        base = L[L.touch_session.isin(NIGHT)] if scope == "overnight taps" else L
        plans = [(b, one, None) for b in (250, 400, 500, 750, 1000) for one in ("skip", "1 micro all-out 0.5R")]
        plans += [(cap, f"fixed {k} micros", (k, cap)) for k in (2, 4) for cap in (500, 750, 1000, 1500)]
        for budget, one, fixed in plans:
                T = size_trades(base, budget, "skip" if one == "skip" else "take", fixed)
                if T.empty:
                    continue
                keep[(scope, budget, one)] = T
                p = T.pnl_usd
                streak = best = 0
                for x in T.sort_values("exit_time").pnl_usd:
                    streak = streak + 1 if x <= 0 else 0
                    best = max(best, streak)
                eq = p.to_numpy()[np.argsort(T.exit_time.to_numpy())].cumsum()
                row = {"scope": scope, "risk_budget_usd": budget, "one_micro": one, "trades": len(T),
                       "trades_per_month": round(len(T) / span_m, 2), "skipped_too_big_stop": len(base) - len(T),
                       "avg_micros": round(T.micros.mean(), 1), "median_risk_usd": round(T.risk_usd.median(), 0),
                       "green_pct": round(100 * (p > 0).mean(), 1), "max_losing_streak": best,
                       "avg_usd_per_trade": round(p.mean(), 0), "usd_per_month": round(p.sum() / span_m, 0),
                       "biggest_loss_usd": round(p.min(), 0),
                       "max_drawdown_usd": round((np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max(), 0),
                       "years_profitable": f"{int((T.groupby(T.entry_time.dt.year).pnl_usd.sum()[lambda s: s.index >= 2022] > 0).sum())}/5"}
                for mode in ("trailing", "static"):
                    a = account(T, mode)
                    row.update({f"{mode}_{k}": v for k, v in a.items() if k != "break_dates"})
                    row[f"{mode}_break_dates"] = ", ".join(a["break_dates"])
                rows.append(row)
    G = pd.DataFrame(rows)
    G.to_csv(out / "sizing_plans.csv", index=False)
    for (scope, b, one), T in keep.items():
        if scope == "overnight taps":
            tag = f"{one.replace(' ', '_')}_cap{b}"
            T.to_csv(out / f"trades_overnight_{tag}.csv", index=False)
            T.groupby(T.exit_time.dt.to_period("M")).pnl_usd.sum().rename("pnl_usd").to_csv(
                out / f"monthly_overnight_{tag}.csv")
    cols = ["scope", "risk_budget_usd", "one_micro", "trades", "trades_per_month", "skipped_too_big_stop", "avg_micros",
            "median_risk_usd", "green_pct", "max_losing_streak", "avg_usd_per_trade", "usd_per_month",
            "biggest_loss_usd", "max_drawdown_usd", "years_profitable", "trailing_account_breaks",
            "static_account_breaks", "trailing_median_days_to_+1000", "trailing_median_days_to_+2500",
            "trailing_median_days_to_+5000"]
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# MNQ sizing for a $2,500 max-loss prop account (setup 2 with partials)\n\n```\n" + __doc__ + "```\n\n")
        fh.write(_md(G[cols]) + "\n\nBreak dates (trailing):\n\n" + _md(G[["scope", "risk_budget_usd", "one_micro",
                                                                          "trailing_break_dates"]]) + "\n")
    return {"G": G, "cols": cols}


if __name__ == "__main__":
    r = run()
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    print(r["G"][r["cols"]].to_string(index=False))
    print(r["G"][["scope", "risk_budget_usd", "one_micro", "trailing_break_dates", "static_break_dates"]].to_string(index=False))
