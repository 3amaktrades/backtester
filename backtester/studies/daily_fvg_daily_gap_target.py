"""Daily gap plan: an unmitigated OPPOSITE daily gap as the runner target.

Plan as now (flat by 4 PM, NQ + ES, followers, first part off at 0.5R, then breakeven). Only the runner's target
changes. At entry we look for unmitigated daily fair value gaps pointing against the trade and sitting in its path:
a bearish daily gap ABOVE a long (bullish daily gap BELOW a short), formed on an earlier trading day (any age) and never
touched since it formed. Runner target = the nearest such gap that lies beyond the 0.5R partial:
  "near edge"  first touch of the gap (bottom of a bearish gap above a long)
  "middle"     its 50% level (CE)
  "far edge"   full fill (top of a bearish gap above a long)
No such gap: fall back to 2R ("-> 2R") or close everything at 0.5R ("-> 0.5R").
Also: plan trades grouped by where the nearest opposite daily gap is (inside 0.5R-2R, beyond 2R, none).
Accounts as liquidity_targets: 150k (4 MNQ + 4 MES, 1/4 at 0.5R, max $3,500), 50k (4 MNQ + 3 MES, 1/2, max $1,500).

Run:  python -m backtester.studies.daily_fvg_daily_gap_target  -> .../flat_by_4pm/daily_gap_target/
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import to_ny
from backtester.studies import daily_fvg_50k_flat_4pm as k50
from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs
from backtester.studies.daily_fvg_liq_targets import SPAN_M, TICK, sim_runner
from backtester.studies.daily_fvg_obstacles import PATHS, directions
from backtester.studies.daily_fvg_plan_tweaks import _next_clock

OUT = Path("results/es_ym_daily_fvg/nq_and_es/either_index/flat_by_4pm/daily_gap_target")
P1_M = (pd.Timestamp("2025-01-01") - pd.Timestamp("2021-12-05")).days / 30.44
P2_M = (pd.Timestamp("2026-12-04") - pd.Timestamp("2025-01-01")).days / 30.44


def gaps_for_market(m, A):
    raw = load_bars(PATHS[m])
    adj, _ = back_adjust(raw)
    H, L, O, C = (adj[x].to_numpy() for x in ("high", "low", "open", "close"))
    nyn = to_ny(adj.index).tz_localize(None)
    daily = build_daily(adj)
    F = detect_daily_fvgs(daily)
    li = daily.last_i.to_numpy()
    # first 1m index after the gap's 3rd candle where price touches the gap's near edge
    touch_bear, touch_bull = [], []
    for g in F.itertuples(index=False):
        a = li[g.k_idx] + 1
        if g.direction == "bearish":   # above price: touched when high >= bottom
            hit = np.flatnonzero(H[a:] >= g.bottom)
        else:                          # below price: touched when low <= top
            hit = np.flatnonzero(L[a:] <= g.top)
        t = a + hit[0] if hit.size else len(H)
        (touch_bear if g.direction == "bearish" else touch_bull).append((a, t, g.bottom, g.top))
    bear, bull = np.array(touch_bear), np.array(touch_bull)
    info = []
    for r in A.itertuples():
        f = int(nyn.searchsorted(pd.Timestamp(r.entry_time)))
        d = r.d
        E = O[f] + d * TICK
        cap = max(int(nyn.searchsorted(_next_clock(pd.Timestamp(r.entry_time), "16:00", 1))), f + 1)
        G = bear if d == 1 else bull
        live = G[(G[:, 0] <= f) & (G[:, 1] >= f)]
        out = []
        for a, t, bot, top in live:
            near, far = (bot, top) if d == 1 else (top, bot)
            dn = d * (near - E)
            if dn > 0:
                out.append((dn, d * ((bot + top) / 2 - E), d * (far - E)))
        info.append({"i": r.Index, "f": f, "cap": cap, "E": E, "gaps": sorted(out)})
    return H, L, O, C, nyn, info


def run(out_dir=OUT):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    A = k50.load()
    dirs = directions()
    other = {"NQ": "ES", "ES": "NQ"}
    A["d"] = [dirs[m if k == "own" else other[m]].get(fv) for m, k, fv in zip(A.market, A.kind, A.fvg_id)]
    A["d"] = A.d.astype(int)
    variants = {"2R (now)": None}
    for e in ("near edge", "middle", "far edge"):
        for fb in ("2R", "0.5R"):
            variants[f"daily gap {e} -> {fb}"] = (e, fb)
    res = {v: A.copy() for v in variants}
    A["gap_where"] = "none"
    for m in ("NQ", "ES"):
        H, L, O, C, nyn, info = gaps_for_market(m, A[A.market == m])
        for c in info:
            r = A.loc[c["i"]]
            dist = r.stop_pts
            if c["gaps"]:
                dn = c["gaps"][0][0]
                A.loc[c["i"], "gap_where"] = ("before 0.5R" if dn <= 0.5 * dist else "between 0.5R and 2R"
                                              if dn <= 2 * dist else "beyond 2R")
                A.loc[c["i"], "nearest_gap_R"] = dn / dist
            for v, spec in variants.items():
                if spec is None:
                    continue
                e, fb = spec
                k = {"near edge": 0, "middle": 1, "far edge": 2}[e]
                ok = [g[k] for g in c["gaps"] if g[k] > 0.5 * dist + TICK]
                t = min(ok) if ok else None
                if t is None and fb == "0.5R":
                    res[v].loc[c["i"], ["leg2_pts", "exit_time", "roll2", "runner_target_R"]] = [
                        r.leg1_pts, r.exit1_time, r.roll1, 0.5]
                    continue
                T2 = 2 * dist if t is None else t
                g1, g2, j1, j2, dd = sim_runner(H, L, O, C, r.d, c["f"], c["cap"], c["E"], dist, T2)
                res[v].loc[c["i"], ["leg2_pts", "exit_time", "open_dd_pts", "runner_target_R"]] = [g2, nyn[j2], dd, T2 / dist]
    rows = []
    for v, X in res.items():
        X = X.assign(exit_time=pd.to_datetime(X.exit_time))
        run = X.runner_target_R.fillna(2.0) > 0.5
        hit = (X.leg2_pts >= X.runner_target_R.fillna(2.0) * X.stop_pts - 1e-6) & run
        for acct, (nn, ne_, frac, cap) in {"150k": (4, 4, 0.25, 3500), "50k": (4, 3, 0.5, 1500)}.items():
            T = k50.size(X, nn, ne_, frac, cap)
            if acct == "150k":
                a = ne.account_row(v, T, SPAN_M)
                dip, br = a["worst_dip_usd"], a["account_breaks"]
            else:
                a = k50.summary(v, T, SPAN_M)
                dip, br = a["worst_dip_usd"], a["breaks"]
            p1, p2 = T[T.entry_time < "2025-01-01"], T[T.entry_time >= "2025-01-01"]
            rows.append({"account": acct, "runner_target": v, "trades": len(T),
                         "green_pct": round(100 * (T.pnl_usd > 0).mean(), 1),
                         "runner_hits_target_pct": round(100 * hit[run].mean(), 1),
                         "median_runner_target_R": round(X.runner_target_R.fillna(2.0)[run].median(), 2),
                         "avg_R": round(T.R.mean(), 3), "usd_per_month": round(T.pnl_usd.sum() / SPAN_M, 0),
                         "usd_per_month_2022_24": round(p1.pnl_usd.sum() / P1_M, 0),
                         "usd_per_month_2025_26": round(p2.pnl_usd.sum() / P2_M, 0),
                         "worst_dip_usd": dip, "breaks": br})
        X.to_csv(out / f"trades_{v.replace(' ', '_').replace('->', 'to').replace('(', '').replace(')', '')}.csv", index=False)
    S = pd.DataFrame(rows)
    S.to_csv(out / "summary.csv", index=False)
    T = k50.size(A.assign(exit_time=pd.to_datetime(A.exit_time)), 4, 4, 0.25, 3500)
    W = T.groupby("gap_where").apply(lambda g: pd.Series({
        "trades": len(g), "green_pct": round(100 * (g.pnl_usd > 0).mean(), 1),
        "reach_2R_pct": round(100 * (g.leg2_pts >= 1.95 * g.stop_pts).mean(), 1), "avg_R": round(g.R.mean(), 3),
        "avg_R_2022_24": round(g[g.entry_time < "2025-01-01"].R.mean(), 3),
        "avg_R_2025_26": round(g[g.entry_time >= "2025-01-01"].R.mean(), 3),
        "usd_per_month": round(g.pnl_usd.sum() / SPAN_M, 0)}), include_groups=False).reset_index()
    W.to_csv(out / "plan_trades_by_daily_gap_in_path.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Opposite daily gap as the runner target\n\n```\n" + __doc__ + "```\n\n## Results\n\n" + _md(S)
                 + "\n\n## Current plan (150k), by where the nearest opposite daily gap is\n\n" + _md(W) + "\n")
    return S, W


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 30)
    S, W = run()
    print(S.to_string(index=False))
    print(W.to_string(index=False))
