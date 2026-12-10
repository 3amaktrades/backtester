"""NQ + ES plan re-tuned for prop firms that make you flat by 4 PM ET.

Rule: every position is closed by 4:00 PM New York time on its trading day. An Asia entry at 8 PM Monday or a
London entry at 3 AM Tuesday both close (if still open) at 4 PM Tuesday. Entries between 4 PM and 6 PM ET are not
taken (no new trades after the cut-off until the next session opens). Exit price = close of the 3:59 PM bar.
Everything else as the adopted plan: overnight first taps (Asia, London, NY pre-market), 1m IFVG, enter at the next
1m open, stop at the gap edge, 4 MNQ + 4 MES on one 150k account ($7,500 EOD trailing, $4,500 daily), follower trades
with the matched stop.

New baseline = the adopted plan + flat by 4 PM: 2 of 4 micros off at 0.5R, then stop to breakeven, runner 2R,
followers on, skip risk > $3,500.

Re-tuned (all combinations):
  runner target   1R, 1.5R, 2R, 3R, or session H/L (nearest untaken Asia / London / NY session high for buys, low
                  for sells, beyond 0.5R; 2R when there is none)
  breakeven       stop to entry after 0.5R, or keep the original stop
  partial         micros sold at 0.5R out of 4: 0 (no partial), 1, 2 (now), 3; or all 4 at 0.5R
  followers       on / off
  max risk        $2,000, $2,500, $3,500 (now), $4,500 (= the daily limit, the most one trade can risk)
Out-of-sample: the combo with the most $/month in Dec 2021-2024 that never broke the account is picked, then
checked on 2025-2026 (each period its own fresh account).
"""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data import rolls, store
from backtester.studies import daily_fvg_either_index as ei
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies import daily_fvg_plan_tweaks as pt
from backtester.studies import daily_fvg_runner_be as rb
from backtester.studies.daily_fvg_first_touch import build_daily, detect_daily_fvgs
from backtester.studies.daily_fvg_timing_liquidity import add_liquidity

OUT = pt.EI / "flat_by_4pm"
TARGETS = {"1R": 1.0, "1.5R": 1.5, "2R": 2.0, "3R": 3.0, "session H/L": "session"}
CAPS = (2000, 2500, 3500, 4500)
SPLITS = {0: "no partial (all 4 run)", 1: "1 of 4 at 0.5R", 2: "2 of 4 at 0.5R", 3: "3 of 4 at 0.5R",
          4: "all 4 at 0.5R"}
NO_CAP = 1e9
TICK_USD = 0.5          # same roll-cost convention as daily_fvg_mnq_prop.size_trades


def _sess_target(fr, E, d):
    v = getattr(fr, "liq_session", np.nan)
    return v if np.isfinite(v) and v > E + 0.5 * d + 0.25 else E + 2 * d


def _flat_legs(orig):
    cache = {}

    def legs(adj, raw, fills, *a, **kw):
        if len(fills) == 0:
            return orig(adj, raw, fills, *a, **kw)
        idx = adj.index
        ny = idx[fills.fill_bar.to_numpy()].tz_convert("America/New_York").tz_localize(None)
        mins = ny.hour * 60 + ny.minute
        ok = ~((mins >= 16 * 60) & (mins < 18 * 60))          # no new entries 4-6 PM
        fills = fills[np.asarray(ok)].copy()
        ny = ny[np.asarray(ok)]
        caps = []
        for fb, cap, e in zip(fills.fill_bar.to_numpy(), fills.cap.to_numpy(), ny):
            cut = pt._next_clock(e, "16:00", 1).tz_localize("America/New_York").tz_convert("UTC")
            caps.append(max(min(int(cap), int(idx.searchsorted(cut))), fb + 1))
        fills = fills.assign(cap=caps)
        if "liq_session" not in fills:
            key = id(adj)
            if key not in cache:
                daily = build_daily(adj)
                cache[key] = (daily, detect_daily_fvgs(daily))
            fills = add_liquidity(fills, adj, *cache[key])
        return orig(adj, raw, fills, *a, **kw)
    return legs


def _patch_loaders():
    lb, ba = lru_cache(None)(store.load_bars), {}

    def back_adj(raw):
        if id(raw) not in ba:
            ba[id(raw)] = rolls.back_adjust(raw)
        return ba[id(raw)]
    for mod in (rb, ei):
        mod.load_bars, mod.back_adjust = lb, back_adj


def simulate(out):
    """All trades (no risk cap yet) for each runner target x breakeven, with leg points per micro."""
    _patch_loaders()
    nq = ne._load(ne.NQ_T, ne.NQ_E, "NQ", 2.0)
    es = ne._load(ne.ES_DIR / "trades_overnight_4_mes.csv", ne.ES_DIR / "entries.csv", "ES", 5.0)
    lead = {"NQ": ei.leader_taps(nq, ne.NQ_E, "S2"), "ES": ei.leader_taps(es, ne.ES_DIR / "entries.csv", "A_1m")}
    o_legs, o_size = mp.legs, mp.size_trades
    flat = _flat_legs(o_legs)
    mp.size_trades = lambda L, b, one_micro="skip", fixed=None: o_size(L, b, fixed=(4, NO_CAP))
    allT = []
    try:
        for tname, k in TARGETS.items():
            fn = _sess_target if k == "session" else (lambda fr, E, d, k=k: E + k * d)
            for be in (True, False):
                mp.legs = lambda adj, raw, fills, *a, fn=fn, be=be, **kw: flat(adj, raw, fills, *a, **{**kw, "runner": fn, "breakeven": be})
                parts = [rb.normal_trades("NQ", set(nq.fvg_id), 2.0, be), rb.normal_trades("ES", set(es.fvg_id), 2.0, be)]
                for leader, fol in (("NQ", "ES"), ("ES", "NQ")):
                    parts.append(ei.follower_trades(lead[leader], lead[fol], fol)[0]["matched"])
                T = pd.concat(parts).assign(target=tname, breakeven=be)
                allT.append(T)
                print(f"  simulated {tname} BE={be}: {len(T)} trades", flush=True)
    finally:
        mp.legs, mp.size_trades = o_legs, o_size
    A = pd.concat(allT, ignore_index=True)
    A["kind"] = np.where(A.follower_rule.fillna("") != "", "follower", "own")
    A.to_csv(out / "all_trades_all_targets_uncapped.csv", index=False)
    return A


def resize(T, k1):
    """P&L for 4 micros with k1 sold at 0.5R and 4 - k1 running (k1 = 4: all at 0.5R)."""
    comm = mp.COMM_RT
    leg1 = T.leg1_pts * T.pt - comm - T.roll1 * (comm + TICK_USD)
    leg2 = T.leg2_pts * T.pt - comm - T.roll2 * (comm + TICK_USD)
    if k1 == 4:
        # all out at 0.5R: the whole position follows leg 1 (exit1_time)
        T = T.assign(exit_time=T.exit1_time)
        leg2 = leg1
    return T.assign(micros=4, risk_usd=4 * (T.stop_pts * T.pt + comm), pnl_usd=(k1 * leg1 + (4 - k1) * leg2).round(2),
                    R=lambda x: x.pnl_usd / x.risk_usd)


def plan(A, target="2R", be=True, k1=2, followers=True, cap=3500):
    T = A[(A.target == target) & (A.breakeven == be)]
    if not followers:
        T = T[T.kind == "own"]
    T = resize(T, k1)
    T = T[T.risk_usd <= cap]
    T = T.assign(trade_day=(T.entry_time + pd.Timedelta(hours=6)).dt.normalize())
    return T


def name(target, be, k1, followers, cap):
    return f"{target} | {'BE' if be else 'no BE'} | {SPLITS[k1]} | {'followers' if followers else 'no followers'} | max ${cap:,}"


def run(out_dir=OUT, resim=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "all_trades_all_targets_uncapped.csv"
    if f.exists() and not resim:
        A = pd.read_csv(f, parse_dates=["entry_time", "exit1_time", "exit_time"])
    else:
        A = simulate(out)
    # check: everything flat by 4 PM of its trading day
    td = (A.entry_time + pd.Timedelta(hours=6)).dt.normalize()
    late = A.exit_time > td + pd.Timedelta(hours=16)
    check = pd.DataFrame([{"trades_2R_BE_uncapped": int(((A.target == "2R") & A.breakeven).sum()),
                           "exits_after_4pm_of_trading_day": int(late.sum()),
                           "asia_london_entries_closed_at_4pm_by_time": int(((A.target == "2R") & A.breakeven
                                                                           & A.touch_session.isin(["asia", "london"])
                                                                           & (A.exit_time.dt.strftime("%H:%M") == "15:59")).sum())}])
    old = pt.load_base()
    rows = [pt.row("OLD plan, held past 4 PM (not allowed)", old),
            pt.row("NEW baseline: 2R + BE, flat by 4 PM", plan(A))]
    one = []
    for tg in TARGETS:
        for be in (True, False):
            one.append(pt.row(f"target {tg}, {'BE' if be else 'no BE'}", plan(A, tg, be)))
    for k1 in SPLITS:
        one.append(pt.row(f"partial: {SPLITS[k1]}", plan(A, k1=k1)))
    one.append(pt.row("no followers", plan(A, followers=False)))
    for c in CAPS:
        one.append(pt.row(f"max risk ${c:,}", plan(A, cap=c)))
    one = pd.DataFrame(one)[pt.COLS]
    # grid + out-of-sample
    grid, seen = [], set()
    for tg in TARGETS:
        for be in (True, False):
            for k1 in SPLITS:
                for fol in (True, False):
                    for cap in CAPS:
                        if k1 == 4:          # target and breakeven do not matter when everything sells at 0.5R
                            key = (k1, fol, cap)
                            if key in seen:
                                continue
                            seen.add(key)
                        T = plan(A, tg, be, k1, fol, cap)
                        n = "0.5R all out | " + ('followers' if fol else 'no followers') + f" | max ${cap:,}" \
                            if k1 == 4 else name(tg, be, k1, fol, cap)
                        r = pt._periods(n, T)
                        full = pt.row(n, T)
                        r.update({"full_usd_per_month": full["usd_per_month"], "full_worst_dip_usd": full["worst_dip_usd"],
                                  "full_breaks": full["account_breaks"], "full_green_pct": full["green_pct"]})
                        grid.append(r)
    G = pd.DataFrame(grid)
    G["pick_rank"] = G.pick_usd_per_month.where(G.pick_breaks == 0).rank(ascending=False, method="min")
    G["check_rank"] = G.check_usd_per_month.rank(ascending=False, method="min")
    G = G.sort_values("pick_rank")
    G.to_csv(out / "grid_all.csv", index=False)
    base_n = name("2R", True, 2, True, 3500)
    hi = G[(G.pick_breaks == 0) & (G.pick_green_pct >= 70)].sort_values("pick_usd_per_month", ascending=False)
    picks = {"PICKED on 2022-24 (any win rate)": G.iloc[0].plan,
             "PICKED on 2022-24 (70%+ green trades)": hi.iloc[0].plan}
    picked = G[G.plan.isin([base_n, *picks.values()])]

    def parse(n):
        bp = [p.strip() for p in n.split("|")]
        cap = int(bp[-1].replace("max $", "").replace(",", ""))
        if bp[0].startswith("0.5R"):
            return plan(A, "2R", True, 4, bp[1] == "followers", cap)
        k1 = {v: k for k, v in SPLITS.items()}[bp[2]]
        return plan(A, bp[0], bp[1] == "BE", k1, bp[3] == "followers", cap)
    for i, (lab, n) in enumerate(picks.items()):
        Tb = parse(n)
        rows.append(pt.row(f"{lab}: {n}", Tb))
        Tb.to_csv(out / f"trades_picked_plan_{i + 1}.csv", index=False)
    plan(A).to_csv(out / "trades_new_baseline.csv", index=False)
    tabs = {"flat_by_4pm_check": check, "headline": pd.DataFrame(rows)[pt.COLS], "one_change_at_a_time": one,
            "picked_vs_baseline_out_of_sample": picked, "grid_top25_by_pick_period": G.head(25)}
    pt._write(out, "NQ + ES plan, flat by 4 PM", __doc__, tabs)
    return tabs


if __name__ == "__main__":
    pd.set_option("display.width", 400)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 80)
    for k, t in run(resim="resim" in sys.argv).items():
        print(f"\n== {k} ==")
        print(t.to_string(index=False))
