"""Daily gap plan: use liquidity as the RUNNER target (instead of 2R).

Plan as now (flat by 4 PM, NQ + ES, followers, first part off at 0.5R, then stop to breakeven). Only the runner's
target changes. Candidate targets, read off the chart at entry (closed candles only, last 5 trading days):
- equal_highs:  two untaken 15-minute swing highs within 3% of a daily range of each other (lows for a short).
                Target = the higher of the two (where the stops rest), needs 1 tick through.
- accumulation: an 8-hour tight range (8 one-hour candles, high-to-low <= 20% of a daily range) whose top (long) /
                bottom (short) is still untaken. Target = that top / bottom.
- gap_4h:       an unmitigated 4-hour fair value gap pointing against the trade (bearish above a long). Target = its
                near edge (first touch).
Each target must lie beyond the 0.5R partial (otherwise ignored). Choices:
  "<type> nearest"   the nearest level of that type beyond 0.5R
  "<type> farthest"  the farthest one (still from the last 5 days)
  "any nearest"      nearest level of the three types; "any farthest" the farthest of them
When there is no such level: fall back to 2R ("-> 2R") or close the whole position at 0.5R ("-> 0.5R").
Accounts: 150k (4 MNQ + 4 MES, 1 of 4 off at 0.5R, skip risk > $3,500, $7.5k EOD trailing) and 50k
(4 MNQ + 3 MES, half off at 0.5R, skip risk > $1,500, $2.5k EOD trailing, $1.5k daily). Periods: 2022-24 vs 2025-26.

Run:  python -m backtester.studies.daily_fvg_liq_targets  -> .../flat_by_4pm/liquidity_targets/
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
from backtester.studies.daily_fvg_first_touch import _md, build_daily
from backtester.studies.daily_fvg_obstacles import ACC_LEN, ACC_MAX, EQ_TOL, LOOK, PATHS, directions
from backtester.studies.daily_fvg_plan_tweaks import _next_clock
from backtester.studies.ny_am_sweep import build_levels, htf

FB = Path("results/es_ym_daily_fvg/nq_and_es/either_index/flat_by_4pm")
OUT = FB / "liquidity_targets"
TICK = SLIP = 0.25
SPAN_M = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44


def candidates(m, A):
    """Per trade: entry, fill bar, cap bar, mirrored price arrays are rebuilt later; levels in points beyond entry."""
    raw = load_bars(PATHS[m])
    adj, _ = back_adjust(raw)
    H, L, O, C = (adj[x].to_numpy() for x in ("high", "low", "open", "close"))
    ny = to_ny(adj.index)
    nyn = ny.tz_localize(None)
    daily = build_daily(adj)
    atr = (daily.high - daily.low).rolling(14).mean().shift(1)
    lv = build_levels(adj, ny, H, L)
    s15, g4 = lv[lv.tf == "15m"], lv[lv.tf == "gap_4h"]
    h1, l1, _, la1 = htf(adj, ny, "1h")
    info = []
    for r in A.itertuples():
        f = int(nyn.searchsorted(pd.Timestamp(r.entry_time)))
        d = r.d
        E = O[f] + d * TICK
        cut = _next_clock(pd.Timestamp(r.entry_time), "16:00", 1)
        cap = max(int(nyn.searchsorted(cut)), f + 1)
        day = daily.index[daily.index.searchsorted(pd.Timestamp(r.entry_time) + pd.Timedelta(hours=6), side="right") - 1]
        a = atr.get(day, np.nan)
        live = s15[(s15.live_from <= f) & ((s15.taken < 0) | (s15.taken >= f)) & (s15.live_from > f - LOOK)]
        side = "high" if d == 1 else "low"
        p = np.sort(live[live.side == side].price.to_numpy())
        eqs = [max(p[i], p[i + 1]) if d == 1 else min(p[i], p[i + 1]) for i in range(len(p) - 1) if p[i + 1] - p[i] <= EQ_TOL * a]
        closed = np.flatnonzero((la1 < f) & (la1 >= f - LOOK))
        accs = []
        for k in range(len(closed) - ACC_LEN + 1):
            idx = closed[k:k + ACC_LEN]
            if idx[-1] - idx[0] != ACC_LEN - 1:
                continue
            top, bot = h1[idx].max(), l1[idx].min()
            if top - bot <= ACC_MAX * a:
                end = la1[idx[-1]]
                if d == 1 and H[end + 1:f].max(initial=-np.inf) < top:
                    accs.append(top)
                if d == -1 and L[end + 1:f].min(initial=np.inf) > bot:
                    accs.append(bot)
        gg = g4[(g4.side == side) & (g4.live_from <= f) & ((g4.taken < 0) | (g4.taken >= f)) & (g4.live_from > f - LOOK)]
        gaps = gg.price.tolist()
        # distance beyond entry in points (positive = in the trade's favour)
        to_d = lambda xs: sorted({round(d * (x - E), 4) for x in xs})
        info.append({"i": r.Index, "f": f, "cap": cap, "E": E, "eq": to_d(eqs), "acc": to_d(accs), "gap": to_d(gaps)})
    return adj, H, L, O, C, info


def sim_runner(H, L, O, C, d, f, cap, E, dist, T2):
    """Runner leg in points, exactly like mp.legs (targets need 1 tick through, not on the fill bar; stop same-bar
    first; breakeven after 0.5R). Returns (leg1, leg2, exit1 idx, exit2 idx, open drawdown pts)."""
    if d == 1:
        Ls, Hs, Os, Cs = L[f:cap], H[f:cap].copy(), O[f:cap], C[f:cap]
    else:
        Ls, Hs, Os, Cs = -H[f:cap], -L[f:cap].copy(), -O[f:cap], -C[f:cap]
    Em = d * E
    Hs[0] = -np.inf
    S, T1, T2m = Em - dist, Em + 0.5 * dist, Em + T2
    first = lambda m: (int(np.flatnonzero(m)[0]) if m.any() else None)
    spx = lambda j, lvl: (min(lvl, Os[j]) if j > 0 else lvl) - SLIP
    n = len(Ls)
    si, pi, ti = first(Ls <= S), first(Hs >= T1 + TICK), first(Hs >= T2m + TICK)
    if si is not None and (pi is None or si <= pi):
        g1 = g2 = spx(si, S) - Em
        j1 = j2 = si
    elif pi is None:
        g1 = g2 = Cs[n - 1] - Em
        j1 = j2 = n - 1
    else:
        g1, j1 = T1 - Em, pi
        b = first(Ls[pi + 1:] <= Em)
        b = None if b is None else pi + 1 + b
        if b is not None and (ti is None or b <= ti):
            g2, j2 = spx(b, Em) - Em, b
        elif ti is not None:
            g2, j2 = T2m - Em, ti
        else:
            g2, j2 = Cs[n - 1] - Em, n - 1
    dd = float(min(max(Em - Ls[:max(j1, j2) + 1].min(), 0.0), dist + SLIP))
    return g1, g2, f + j1, f + max(j1, j2), dd


def choose(c, dist, kind, how):
    pools = {"equal_highs": c["eq"], "accumulation": c["acc"], "gap_4h": c["gap"],
             "any": c["eq"] + c["acc"] + c["gap"]}[kind]
    ok = [x for x in pools if x > 0.5 * dist + TICK]
    if not ok:
        return None
    return min(ok) if how == "nearest" else max(ok)


def run(out_dir=OUT):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    A = k50.load()   # all plan trades, 2R + breakeven, uncapped, legs per micro
    dirs = directions()
    other = {"NQ": "ES", "ES": "NQ"}
    A["d"] = [dirs[m if k == "own" else other[m]].get(fv) for m, k, fv in zip(A.market, A.kind, A.fvg_id)]
    assert A.d.notna().all()
    A["d"] = A.d.astype(int)
    variants = {"2R (now)": ("2R", None, None)}
    for kind in ("equal_highs", "accumulation", "gap_4h", "any"):
        for how in ("nearest", "farthest"):
            for fb in ("2R", "0.5R"):
                variants[f"{kind} {how} -> {fb}"] = (kind, how, fb)
    res = {v: A.copy() for v in variants}
    checks, rows_has = [], []
    for m in ("NQ", "ES"):
        sub = A[A.market == m]
        adj, H, L, O, C, info = candidates(m, sub)
        nyn = to_ny(adj.index).tz_localize(None)
        for c in info:
            r = A.loc[c["i"]]
            dist = r.stop_pts
            g1, g2, j1, j2, dd = sim_runner(H, L, O, C, r.d, c["f"], c["cap"], c["E"], dist, 2 * dist)
            checks.append({"market": m, "leg1_diff": g1 - r.leg1_pts, "leg2_diff": g2 - r.leg2_pts})
            rows_has.append({"i": c["i"], "eq": len([x for x in c["eq"] if x > 0.5 * dist]),
                             "acc": len([x for x in c["acc"] if x > 0.5 * dist]),
                             "gap": len([x for x in c["gap"] if x > 0.5 * dist])})
            for v, (kind, how, fb) in variants.items():
                if kind == "2R":
                    continue
                t = choose(c, dist, kind, how)
                if t is None and fb == "0.5R":
                    # whole position at 0.5R
                    res[v].loc[c["i"], ["leg2_pts", "exit_time", "roll2"]] = [r.leg1_pts, r.exit1_time, r.roll1]
                    res[v].loc[c["i"], "runner_target_R"] = 0.5
                    continue
                T2 = 2 * dist if t is None else t
                g1, g2, j1, j2, dd = sim_runner(H, L, O, C, r.d, c["f"], c["cap"], c["E"], dist, T2)
                res[v].loc[c["i"], ["leg2_pts", "exit_time", "open_dd_pts", "runner_target_R"]] = [
                    g2, nyn[j2], dd, T2 / dist]
    K = pd.DataFrame(checks)
    K.describe().to_csv(out / "check_rebuild_vs_plan.csv")
    print("rebuild check (points):", K.leg1_diff.abs().max(), K.leg2_diff.abs().max(),
          (K.leg2_diff.abs() > 0.01).mean())
    has = pd.DataFrame(rows_has).set_index("i")
    has_pct = {k: round(100 * (has[k] > 0).mean(), 1) for k in has}
    has_pct["any"] = round(100 * (has.sum(1) > 0).mean(), 1)
    rows = []
    for v, X in res.items():
        X = X.assign(exit_time=pd.to_datetime(X.exit_time))
        for acct, (nn, ne_, frac, cap, fn) in {"150k": (4, 4, 0.25, 3500, ne.account_row),
                                                "50k": (4, 3, 0.5, 1500, None)}.items():
            T = k50.size(X, nn, ne_, frac, cap)
            if acct == "150k":
                a = ne.account_row(v, T, SPAN_M)
                r = {"account": acct, "runner_target": v, "trades": a["trades"], "green_pct": a["green_pct"],
                     "avg_R": round(T.R.mean(), 3), "usd_per_month": a["usd_per_month"],
                     "worst_dip_usd": a["worst_dip_usd"], "breaks": a["account_breaks"],
                     "worst_month_usd": a["worst_month_usd"], "longest_losing_streak": a["longest_losing_streak"]}
            else:
                a = k50.summary(v, T, SPAN_M)
                r = {"account": acct, "runner_target": v, "trades": a["trades"], "green_pct": a["green_pct"],
                     "avg_R": round(T.R.mean(), 3), "usd_per_month": a["usd_per_month"],
                     "worst_dip_usd": a["worst_dip_usd"], "breaks": a["breaks"],
                     "worst_month_usd": a["worst_month_usd"], "longest_losing_streak": a["longest_losing_streak"]}
            p1, p2 = T[T.entry_time < "2025-01-01"], T[T.entry_time >= "2025-01-01"]
            r["usd_per_month_2022_24"] = round(p1.pnl_usd.sum() / ((pd.Timestamp("2025-01-01") - pd.Timestamp("2021-12-05")).days / 30.44), 0)
            r["usd_per_month_2025_26"] = round(p2.pnl_usd.sum() / ((pd.Timestamp("2026-12-04") - pd.Timestamp("2025-01-01")).days / 30.44), 0)
            r["avg_R_2022_24"], r["avg_R_2025_26"] = round(p1.R.mean(), 3), round(p2.R.mean(), 3)
            run_hit = (X.loc[T.index if False else X.index].leg2_pts >= X.runner_target_R * X.stop_pts - 1e-6) if "runner_target_R" in X else None
            rows.append(r)
        X.to_csv(out / f"trades_{v.replace(' ', '_').replace('>', '').replace('(', '').replace(')', '')}.csv", index=False)
    S = pd.DataFrame(rows)
    S.to_csv(out / "summary.csv", index=False)
    Hd = pd.DataFrame([has_pct])
    Hd.to_csv(out / "how_often_a_target_exists_pct.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Liquidity as the runner target\n\n```\n" + __doc__ + "```\n\n## How often each target exists beyond "
                 "0.5R (% of trades)\n\n" + _md(Hd) + "\n\n## Results\n\n" + _md(S) + "\n")
    return S, Hd


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 30)
    S, Hd = run()
    print(Hd.to_string(index=False))
    print(S.to_string(index=False))
