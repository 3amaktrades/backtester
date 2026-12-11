"""Daily gap plan: wait for a PULLBACK into the inverted 1m gap instead of entering at the next 1-minute open.

Setups = exactly the current plan's trades (NQ + ES overnight first taps + followers, flat by 4 PM, same risk cap on
the ORIGINAL trade), so every row below is about the same list of setups. (Told for a buy; sells are mirrored.)

Entry "now":  next 1m open after the candle that inverts the 1m gap (+1 tick).
Entry "pullback": a limit buy, placed when that candle closes, at the inverted 1m gap's
    near edge (its top) / middle / far edge (its bottom).
  Filled only if price trades 1 tick through the limit, at the limit price (no better fill assumed).
  Cancelled (= missed trade) when the max wait is over (15 / 30 / 60 minutes, or 4 PM), or when price first reaches
  the 0.5R target of the "now" trade. If one 1m candle touches both the limit and that target, we count it as filled
  and do not credit the target on that candle.
Stop:
    gap edge       same stop price as now (daily gap's far edge; followers: the matched stop)
    swing low      1 tick under the lowest price from the daily-gap tap to the inversion candle
    under 1m gap   2% of a daily range under the inverted 1m gap
Targets:
    "new R"        0.5R and 2R measured from the new entry and stop
    "same prices"  the same 0.5R / 2R price levels as the "now" trade (gap-edge stop only)
Size: "same micros" as now, or "same $ risk" as now (more micros when the stop is closer, rounded down, at most 150
micros on the 150k and 50 on the 50k). Orders whose stop is less than 4 ticks away are not placed.
Accounts: 150k = 4 MNQ + 4 MES, 1/4 off at 0.5R, max $3,500. 50k = 4 MNQ + 3 MES, half off at 0.5R, max $1,500.
Stop to breakeven after 0.5R, all flat by 4 PM ET, $1.24 per micro round turn (placeholder), stops slip 1 tick.

Run:  python -m backtester.studies.daily_fvg_pullback_entry  -> .../flat_by_4pm/pullback_entry/
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import to_ny
from backtester.studies import daily_fvg_50k_flat_4pm as k50
from backtester.studies import daily_fvg_either_index as ei
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies.daily_fvg_first_touch import _md
from backtester.studies.daily_fvg_plan_tweaks import _next_clock

OUT = Path("results/es_ym_daily_fvg/nq_and_es/either_index/flat_by_4pm/pullback_entry")
TICK = SLIP = 0.25
SPAN_M = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44
CUT = pd.Timestamp("2025-01-01")
P1_M, P2_M = (CUT - pd.Timestamp("2021-12-05")).days / 30.44, (pd.Timestamp("2026-12-04") - CUT).days / 30.44
LEVELS = ("near edge", "middle", "far edge")
WAITS = {"15 min": 15, "30 min": 30, "60 min": 60, "until 4 PM": 10 ** 6}
ACCTS = {"150k": (4, 4, 0.25, 3500, 150), "50k": (4, 3, 0.5, 1500, 50)}


def ifvg_info():
    """(market, kind, fvg_id) -> fill_bar, entry, sgn, ifvg_top, ifvg_bot, swing, atr (bullish price frame)."""
    cols = ["fvg_id", "fill_bar", "entry", "sgn", "ifvg_top", "ifvg_bot", "swing", "atr"]
    parts = []
    for m, (p, lvl) in {"NQ": (ne.NQ_E, "S2"), "ES": (ne.ES_DIR / "entries.csv", "A_1m")}.items():
        e = pd.read_csv(p)
        e = e[(e.level == lvl) | (e.get("setup", pd.Series(index=e.index, dtype=str)) == lvl)].drop_duplicates("fvg_id")
        parts.append(e[cols].assign(market=m, kind="own"))
    nq = ne._load(ne.NQ_T, ne.NQ_E, "NQ", 2.0)
    es = ne._load(ne.ES_DIR / "trades_overnight_4_mes.csv", ne.ES_DIR / "entries.csv", "ES", 5.0)
    lead = {"NQ": ei.leader_taps(nq, ne.NQ_E, "S2"), "ES": ei.leader_taps(es, ne.ES_DIR / "entries.csv", "A_1m")}
    orig, got = ei.build_entries, []

    def capture(*a, **kw):
        r = orig(*a, **kw)
        got.append(r[0])
        return r
    ei.build_entries = capture
    try:
        for leader, fol in (("NQ", "ES"), ("ES", "NQ")):
            got.clear()
            ei.follower_trades(lead[leader], lead[fol], fol)
            f = got[0]
            parts.append(f[f.level == "A_1m"][cols].assign(market=fol, kind="follower"))
    finally:
        ei.build_entries = orig
    I = pd.concat(parts, ignore_index=True)
    assert not I.duplicated(["market", "kind", "fvg_id"]).any()
    return I


def sim(bars, f, cap, E, S, T1, T2):
    """Same fill rules as mp.legs, with free target prices. bars = (o, h, l, c) in the bullish frame."""
    o, h, l, c = bars
    Ls, Hs, Os = l[f:cap], h[f:cap].copy(), o[f:cap]
    Hs[0] = -np.inf
    n = len(Ls)

    def first(x):
        i = np.flatnonzero(x)
        return int(i[0]) if len(i) else None

    def spx(j, lvl):
        return (min(lvl, Os[j]) if j > 0 else lvl) - SLIP
    si, pi, ti = first(Ls <= S), first(Hs >= T1 + TICK), first(Hs >= T2 + TICK)
    if si is not None and (pi is None or si <= pi):
        g1 = g2 = spx(si, S) - E
        j1 = j2 = si
    elif pi is None:
        g1 = g2 = c[cap - 1] - E
        j1 = j2 = n - 1
    else:
        g1, j1 = T1 - E, pi
        b = first(Ls[pi + 1:] <= E)
        b = None if b is None else pi + 1 + b
        if b is not None and (ti is None or b <= ti):
            g2, j2 = spx(b, E) - E, b
        elif ti is not None:
            g2, j2 = T2 - E, ti
        else:
            g2, j2 = c[cap - 1] - E, n - 1
    dd = float(min(max(E - Ls[:max(j1, j2) + 1].min(), 0.0), E - S + SLIP))
    return g1, g2, f + j1, f + j2, dd


def build():
    """Every setup x entry x stop x target -> one row with the two legs per micro."""
    A = k50.load()
    I = ifvg_info()
    A = A.merge(I, on=["market", "kind", "fvg_id"], how="left", validate="one_to_one")
    assert A.entry.notna().all(), "missing inverted gap"
    rows, chk = [], []
    for m, path in (("NQ", "data/raw/NQ.v.0_ohlcv-1m"), ("ES", "data/raw/ES.v.0_ohlcv-1m")):
        raw = load_bars(path)
        adj, _ = back_adjust(raw)
        o, h, l, c = (adj[x].to_numpy() for x in ("open", "high", "low", "close"))
        frames = {1: (o, h, l, c), -1: (-o, -l, -h, -c)}
        nyn = to_ny(adj.index).tz_localize(None)
        ns, inst = adj.index.asi8, raw["instrument_id"].to_numpy()
        for r in A[A.market == m].itertuples():
            f, d, E0 = int(r.fill_bar), int(r.sgn), r.entry
            bars = frames[d]
            assert nyn[f] == r.entry_time and abs(bars[0][f] + TICK - E0) < 1e-6, "entry does not line up"
            S0 = E0 - r.stop_pts
            T1, T2 = E0 + 0.5 * r.stop_pts, E0 + 2 * r.stop_pts
            cap = max(int(nyn.searchsorted(_next_clock(r.entry_time, "16:00", 1))), f + 1)
            g1, g2, j1, j2, dd = sim(bars, f, cap, E0, S0, T1, T2)
            chk.append(max(abs(g1 - r.leg1_pts), abs(g2 - r.leg2_pts)))
            tight = {"swing low": r.swing - TICK}
            if np.isfinite(r.atr):
                tight["under 1m gap"] = r.ifvg_bot - 0.02 * r.atr
            low, high = bars[2][f:cap], bars[1][f:cap]
            tb = np.flatnonzero(high >= T1 + TICK)
            stop_wait = tb[0] if tb.size else len(low)           # bar where the market trade hits 0.5R

            def add(entry, wait, fb, E, stop_name, S, tg):
                R = E - S
                if R < 4 * TICK and not (wait == "-" and stop_name == "gap edge"):   # never drop a current-plan trade
                    return
                t1, t2 = (T1, T2) if tg == "same prices" else (E + 0.5 * R, E + 2 * R)
                g1, g2, j1, j2, dd = sim(bars, fb, cap, E, S, t1, t2)
                rows.append({"i": r.Index, "market": m, "pt": r.pt, "kind": r.kind, "fvg_id": r.fvg_id, "entry_at": entry,
                             "wait": wait, "stop": stop_name, "targets": tg, "stop_pts": R, "base_stop_pts": r.stop_pts,
                             "base_entry_time": r.entry_time, "entry_time": nyn[fb], "exit1_time": nyn[j1],
                             "exit_time": nyn[max(j1, j2)], "leg1_pts": g1, "leg2_pts": g2, "open_dd_pts": dd,
                             "roll1": int(inst[j1] != inst[fb]), "roll2": int(inst[j2] != inst[fb]),
                             "better_entry_pts": E0 - E, "minutes_waited": (ns[fb] - ns[f]) / 60e9})

            add("now (next open)", "-", f, E0, "gap edge", S0, "new R")
            for sn, S in tight.items():
                add("now (next open)", "-", f, E0, sn, S, "new R")
            for lv, P in zip(LEVELS, (r.ifvg_top, (r.ifvg_top + r.ifvg_bot) / 2, r.ifvg_bot)):
                P = np.floor(P / TICK) * TICK
                hit = np.flatnonzero(low <= P - TICK)
                if not hit.size or hit[0] > stop_wait:
                    continue
                fb = f + int(hit[0])
                for wn, w in WAITS.items():
                    if (ns[fb] - ns[f]) / 60e9 >= w:
                        continue
                    add(lv, wn, fb, P, "gap edge", S0, "new R")
                    add(lv, wn, fb, P, "gap edge", S0, "same prices")
                    for sn, S in tight.items():
                        add(lv, wn, fb, P, sn, S, "new R")
    print("rebuild check, worst difference in points vs the plan:", max(chk))
    assert max(chk) < 1e-6
    return A, pd.DataFrame(rows)


def size(L, acct, same_risk):
    n_nq, n_es, frac, cap, mx = ACCTS[acct]
    cm = mp.COMM_RT
    n0 = np.where(L.market == "NQ", n_nq, n_es)
    risk0 = n0 * (L.base_stop_pts * L.pt + cm)
    risk1 = L.stop_pts * L.pt + cm
    n = np.minimum(np.floor(risk0 / risk1 + 1e-9), mx).astype(int) if same_risk else n0
    k1 = np.floor(frac * n + 0.5).astype(int)
    leg = lambda g, roll: g * L.pt - cm - roll * (cm + 0.5)
    T = L.assign(micros=n, k1=k1, risk_usd=n * risk1,
                 pnl_usd=(k1 * leg(L.leg1_pts, L.roll1) + (n - k1) * leg(L.leg2_pts, L.roll2)).round(2))
    T = T[(risk0 <= cap) & (n > 0)].copy()
    T["exit_time"] = pd.to_datetime(np.where(T.k1 == T.micros, T.exit1_time, T.exit_time))
    T["R"] = T.pnl_usd / T.risk_usd
    return T.sort_values("exit_time").reset_index(drop=True)


def measure(T, acct, setups):
    if acct == "150k":
        a = ne.account_row("x", T, SPAN_M)
        br, usd = a["account_breaks"], a["usd_per_month"]
    else:
        a = k50.summary("x", T, SPAN_M)
        br, usd = a["breaks"], a["usd_per_month"]
    e = T.entry_time < CUT
    return {"setups": setups, "trades": len(T), "filled_pct": round(100 * len(T) / setups, 1),
            "green_pct": round(100 * (T.pnl_usd > 0).mean(), 1), "avg_R": round(T.R.mean(), 3),
            "R_per_setup": round(T.R.sum() / setups, 3), "usd_per_month": usd,
            "usd_per_month_2022_24": round(T[e].pnl_usd.sum() / P1_M, 0),
            "usd_per_month_2025_26": round(T[~e].pnl_usd.sum() / P2_M, 0),
            "worst_dip_usd": a["worst_dip_usd"], "breaks": br, "worst_month_usd": a["worst_month_usd"],
            "longest_losing_streak": a["longest_losing_streak"], "median_stop_pts_NQ": round(T[T.market == "NQ"].stop_pts.median(), 1),
            "median_micros": int(T.micros.median()), "median_better_entry_pts_NQ": round(T[T.market == "NQ"].better_entry_pts.median(), 1)}


def run(out_dir=OUT):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    A, L = build()
    L.to_csv(out / "all_trade_legs.csv", index=False)
    keys = ["entry_at", "wait", "stop", "targets"]
    rows, miss = [], []
    for acct in ACCTS:
        base = size(L[(L.entry_at == "now (next open)") & (L.stop == "gap edge")], acct, False)
        setups = len(base)
        for k, g in L.groupby(keys, sort=False):
            for sr in (False, True):
                if k[0].startswith("now") and k[2] == "gap edge" and sr:
                    continue
                if k[2] != "gap edge" and not sr:
                    continue                             # tighter stops are sized to the same $ risk
                T = size(g, acct, sr)
                if len(T):
                    rows.append({"account": acct, **dict(zip(keys, k)), "size": "same $ risk" if sr else "same micros",
                                 **measure(T, acct, setups)})
        # what the CURRENT entry made on the setups each pullback order filled / missed
        for lv in LEVELS:
            for w in WAITS:
                got = set(L[(L.entry_at == lv) & (L.wait == w) & (L.stop == "gap edge")].i)
                for lab, g in (("filled", base[base.i.isin(got)]), ("missed", base[~base.i.isin(got)])):
                    miss.append({"account": acct, "limit_at": lv, "wait": w, "setups": lab, "trades": len(g),
                                 "now_green_pct": round(100 * (g.pnl_usd > 0).mean(), 1), "now_avg_R": round(g.R.mean(), 3),
                                 "now_usd_per_month": round(g.pnl_usd.sum() / SPAN_M, 0)})
    S, M = pd.DataFrame(rows), pd.DataFrame(miss)
    S.to_csv(out / "summary.csv", index=False)
    M.to_csv(out / "current_entry_on_filled_vs_missed.csv", index=False)
    P = (S[(S.breaks == 0) & (S.entry_at != "now (next open)")].sort_values("usd_per_month_2022_24", ascending=False)
         .groupby("account").head(5))
    P = pd.concat([S[(S.entry_at == "now (next open)") & (S.stop == "gap edge")], P]).sort_values("account", kind="stable")
    P.to_csv(out / "picked_on_2022_24.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Pullback entry for the daily gap plan\n\n```\n" + __doc__ + "```\n\n## Current plan and the top 5 pullback "
                 "versions by 2022-24 $/month (no account break over the full test)\n\n" + _md(P)
                 + "\n\n## What the current entry made on filled vs missed setups\n\n" + _md(M) + "\n\n## Everything\n\n" + _md(S) + "\n")
    return S, M, P


if __name__ == "__main__":
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_rows", 400)
    S, M, P = run()
    c = ["account", "entry_at", "wait", "stop", "targets", "size", "trades", "filled_pct", "green_pct", "avg_R", "R_per_setup",
         "usd_per_month", "usd_per_month_2022_24", "usd_per_month_2025_26", "worst_dip_usd", "breaks", "median_stop_pts_NQ",
         "median_micros"]
    print(S[S.wait.isin(["-", "30 min", "until 4 PM"])][c].to_string(index=False))
    print(P[c].to_string(index=False))
    print(M[M.account == "150k"].to_string(index=False))
