"""Partial profits: take half off at 0.5R, let the other half run (NQ daily FVG first tap).

Example, bullish gap 18,000-18,100: buy 2 contracts at 18,080, stop 17,980 (100 pts risk).
  - Contract 1 sells at 0.5R = 18,130 (+50 pts).
  - Contract 2 (the runner) aims for a bigger target: the session high, 1R (18,180), 2R (18,280) or the nearest
    untouched 1h FVG above.
  - Runner stop: either left at 17,980, or moved to breakeven (18,080) once contract 1 is sold.
Results are for the 2-contract position (1 + 1). The all-out versions (both contracts to one target) are shown for
comparison. Same costs and rules as before: $2.50/side commission per contract (PLACEHOLDER), 1 tick stop slippage,
targets need 1 tick through, stop counted first if stop and target are hit in the same minute, no target on the fill
minute, the breakeven stop starts from the minute AFTER the partial, 20-day time exit, roll = extra round turn.
Setups: S2 = 1m IFVG buy at once, stop far edge +20; VI_M1 = volume imbalance + 5m IFVG + 1m FVG entry,
stop 5m swing +10. Entries come from results/nq_daily_fvg/ltf_fvg_targets/entries_with_fvg_targets.csv.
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
SETUPS = {"S2": ("far", 20), "VI_M1": ("swing", 10)}
RUNNERS = [("1R", "r", 1.0), ("2R", "r", 2.0), ("session_high_low", "col", "liq_session"),
           ("1h_FVG", "col", "fvg_60m_min10")]


def _first(mask):
    i = np.flatnonzero(mask)
    return int(i[0]) if len(i) else None


def simulate_partials(adj, raw, fills):
    o, h, l, c = (adj[x].to_numpy() for x in ("open", "high", "low", "close"))
    inst = raw["instrument_id"].to_numpy()
    t_ns = adj.index.asi8
    rows = []
    for fr in fills.itertuples(index=False):
        kind, buf = SETUPS[fr.setup]
        E = fr.entry
        dist = E - (fr.far if kind == "far" else fr.swing) + buf
        if not np.isfinite(dist) or dist <= 0:
            continue
        S = E - dist
        f, cap = fr.fill_bar, fr.cap
        L, H, O, C = (l, h, o, c) if fr.sgn == 1 else (-h, -l, -o, -c)
        Ls, Hs, Os = L[f:cap], H[f:cap].copy(), O[f:cap]
        Hs[0] = -np.inf
        n = len(Ls)

        def leg_exit(j, px, why):
            roll = int(inst[f + j] != inst[f])
            return px - E - st.RT_COST_PTS - roll * st.ROLL_COST_PTS, j, why

        def stop_px(j, lvl):
            return (min(lvl, Os[j]) if j > 0 else lvl) - st.STOP_SLIP_PTS

        si = _first(Ls <= S)
        T1 = E + 0.5 * dist
        for rname, rkind, rv in RUNNERS:
            T2 = E + rv * dist if rkind == "r" else getattr(fr, rv)
            if not np.isfinite(T2) or T2 < E + st.MIN_LIQ_DIST:
                continue
            ti = _first(Hs >= T2 + st.TICK)
            # all-out at the runner target (both contracts)
            if si is not None and (ti is None or si <= ti):
                a = leg_exit(si, stop_px(si, S), "stop")
            elif ti is not None:
                a = leg_exit(ti, T2, "target")
            else:
                a = leg_exit(n - 1, C[f + n - 1], "time")
            variants = {f"all_out_{rname}": (2 * a[0], a[1], a[2])}
            pi = _first(Hs >= T1 + st.TICK) if T2 > T1 else None
            for be in (False, True):
                name = f"half_0.5R_runner_{rname}_{'BE' if be else 'stop_stays'}"
                if T2 <= T1:
                    continue
                if si is not None and (pi is None or si <= pi):
                    leg = leg_exit(si, stop_px(si, S), "stop")
                    variants[name] = (2 * leg[0], leg[1], "stop")
                    continue
                if pi is None:
                    leg = leg_exit(n - 1, C[f + n - 1], "time")
                    variants[name] = (2 * leg[0], leg[1], "time")
                    continue
                p1 = leg_exit(pi, T1, "partial")[0]
                lvl = E if be else S
                rest = Ls[pi + 1:] <= lvl
                bi = _first(rest)
                bi = None if bi is None else pi + 1 + bi
                if not be and si is not None:
                    bi = si
                if bi is not None and (ti is None or bi <= ti) and not (ti == pi):
                    p2 = leg_exit(bi, stop_px(bi, lvl), "runner_stop")
                elif ti is not None:
                    p2 = leg_exit(ti, T2, "runner_target")
                else:
                    p2 = leg_exit(n - 1, C[f + n - 1], "runner_time")
                variants[name] = (p1 + p2[0], max(pi, p2[1]), p2[2])
            if rname == "1R":
                # also all-out at 0.5R for reference (independent of the runner target)
                pj = _first(Hs >= T1 + st.TICK)
                if si is not None and (pj is None or si <= pj):
                    b = leg_exit(si, stop_px(si, S), "stop")
                elif pj is not None:
                    b = leg_exit(pj, T1, "target")
                else:
                    b = leg_exit(n - 1, C[f + n - 1], "time")
                variants["all_out_0.5R"] = (2 * b[0], b[1], b[2])
            for vname, (pnl, j, why) in variants.items():
                hi = Hs[1:j + 1].max() if j >= 1 else E
                rows.append({"fvg_id": fr.fvg_id, "setup": fr.setup, "plan": vname, "outcome": why,
                             "stop_dist_pts": 2 * dist, "pnl_pts": pnl, "pnl_usd": pnl * st.POINT_VALUE,
                             "entry_time": pd.Timestamp(t_ns[f], tz="UTC").tz_convert("America/New_York").tz_localize(None),
                             "exit_time": pd.Timestamp(t_ns[f + j], tz="UTC").tz_convert("America/New_York").tz_localize(None),
                             "drawdown_pts": E - Ls[:j + 1].min(), "run_pts": max(hi - E, 0.0),
                             "same_minute_stop_and_target": False})
    t = pd.DataFrame(rows)
    return t.drop_duplicates(["fvg_id", "setup", "plan"])


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir=R / "partial_profits") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, _ = back_adjust(raw)
    daily = build_daily(adj)
    span = (adj.index[-1] - adj.index[0]).days
    fills = pd.read_csv(R / "ltf_fvg_targets/entries_with_fvg_targets.csv")
    fills = fills[fills.setup.isin(SETUPS)]
    tr = simulate_partials(adj, raw, fills)
    tr.to_parquet(out / "all_trades.parquet", index=False)
    rows = []
    for (s_, p_), g in tr.groupby(["setup", "plan"]):
        m = metrics(g, span, len(daily), 305, 305.0)
        rows.append({"setup": s_, "plan": p_, "ends_green_pct": round(100 * (g.pnl_usd > 0).mean(), 1), **m})
    G = pd.DataFrame(rows)
    cols = ["setup", "plan", "trades", "ends_green_pct", "max_consecutive_losses", "expectancy_usd", "net_profit_usd",
            "max_drawdown_usd", "profit_factor", "insample_expectancy_usd", "validation_expectancy_usd",
            "oos_expectancy_usd", "years_profitable"]
    G = G.sort_values(["setup", "expectancy_usd"], ascending=[True, False])
    G.to_csv(out / "all_plans.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Partial profits: half off at 0.5R, runner to a bigger target\n\n```\n" + __doc__ + "```\n\n")
        fh.write("Numbers are for a 2-contract position. 'win' for the metrics below = result above +$10.\n\n")
        fh.write(_md(G[cols]) + "\n")
    return {"G": G[cols]}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 300)
    pd.set_option("display.max_rows", 100)
    print(res["G"].to_string(index=False))
