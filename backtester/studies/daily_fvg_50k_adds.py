"""Adding size while already in a trade (50k account, flat by 4 PM, followers on).

Base trade (unchanged): 1m IFVG entry after the first overnight tap, stop at the gap edge, part sold at 0.5R, stop to
breakeven, runner to 2R, everything closed by 4 PM ET.
Add-on triggers (long example, shorts mirrored):
  at 0.5R     the moment the half sells (trade now at breakeven), buy more at the next 1m open; add's stop = the
              original entry (breakeven).
  1m IFVG after 0.5R   after 0.5R, a new bearish 1m FVG forms and a later 1m candle closes above it -> buy at the next
              1m open; stop = the original entry (breakeven).
  5m IFVG     any time after the entry, a bearish 5m FVG that formed after the entry is closed above by a 5m candle
              -> buy at the next 1m open; stop = 1 tick under the lowest low since the entry (never below the
              original stop).
The add rides with the runner: it closes when the runner closes (2R target, breakeven stop, or 4 PM), or earlier at
its own stop. Only one add per trade. No add if the runner is already closed.
Add size (micros per market): "1 each", "half the base size", "same as the base size", or "house money" = as many
as fit so that the add's risk is no bigger than the profit already banked at 0.5R (only for the breakeven adds).
Safety: an add is skipped when (risk still open on the base trade + the add's risk) would be above the trade's max
risk ($1,500 best sizing, $1,000 safer sizing). Base risk counts in full before 0.5R and as 0 after (breakeven).
Open drawdown for the account check = base trade's worst open loss + add's worst open loss (added together, which
is a little stricter than reality). 50k rules: $2,500 EOD trailing max loss, $1,500 daily limit, buffer +$1,500.
Out-of-sample: pick the add rule on Dec 2021-2024 (most $/month, no break), check it on 2025-2026.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.studies import daily_fvg_50k_flat_4pm as k50
from backtester.studies import daily_fvg_either_index as ei
from backtester.studies import daily_fvg_flat_by_4pm as f4
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies import daily_fvg_plan_tweaks as pt
from backtester.studies import daily_fvg_runner_be as rb

OUT = k50.OUT / "adds"
TRIGGERS = ("at 0.5R", "1m IFVG after 0.5R", "5m IFVG")
SLIP, TICK = mp.SLIP, 0.25
BASES = {"best": (4, 3, 0.5, 1500), "safer": (3, 2, 0.25, 1000)}


def _adds_for_fills(adj, fills, buf):
    o, h, l, c = (adj[x].to_numpy() for x in ("open", "high", "low", "close"))
    t_ns = adj.index.asi8
    rows = []
    for fr in fills.itertuples(index=False):
        E = fr.entry
        dist = E - fr.far + buf
        if dist <= 0:
            continue
        S, T1, T2 = E - dist, E + 0.5 * dist, E + 2 * dist
        f, cap = fr.fill_bar, fr.cap
        Lf, Hf, Of, Cf = (l, h, o, c) if fr.sgn == 1 else (-h, -l, -o, -c)
        Ls, Hs, Os, Cs = Lf[f:cap], Hf[f:cap].copy(), Of[f:cap], Cf[f:cap]
        Hs0 = Hs.copy()
        Hs[0] = -np.inf
        n = len(Ls)

        def first(m, start=0):
            i = np.flatnonzero(m[start:])
            return int(i[0]) + start if len(i) else None

        def spx(j, lvl):
            return (min(lvl, Os[j]) if j > 0 else lvl) - SLIP
        si, pi, ti = first(Ls <= S), first(Hs >= T1 + TICK), first(Hs >= T2 + TICK)
        if si is not None and (pi is None or si <= pi):
            j2, px2, pi = si, spx(si, S), None
        elif pi is None:
            j2, px2 = n - 1, Cs[n - 1]
        else:
            b = first(Ls <= E, pi + 1)
            if b is not None and (ti is None or b <= ti):
                j2, px2 = b, spx(b, E)
            elif ti is not None:
                j2, px2 = ti, T2
            else:
                j2, px2 = n - 1, Cs[n - 1]
        ts = pd.Timestamp(t_ns[f], tz="UTC").tz_convert("America/New_York").tz_localize(None)
        out = {"fvg_id": fr.fvg_id, "entry_time": ts}

        def add_leg(k, add_stop, name):
            if k is None:
                return
            a = k + 1                                     # enter at the next 1m open
            if a >= j2 or a >= n:
                return
            A = Os[a]
            if A <= add_stop:
                return
            m = first(Ls <= add_stop, a)
            if m is not None and m <= j2:
                ex, xj = (min(add_stop, Os[m]) if m > a else add_stop) - SLIP, m
            else:
                ex, xj = px2, j2
            out[f"{name}|pts"] = ex - A
            out[f"{name}|risk_pts"] = A - add_stop + SLIP
            out[f"{name}|dd_pts"] = float(min(max(A - Ls[a:xj + 1].min(), 0.0), A - add_stop + SLIP))
            out[f"{name}|before_half"] = pi is None or a <= pi

        if pi is not None:
            add_leg(pi, E, "at 0.5R")
            # 1m IFVG after 0.5R: bearish 1m FVG formed after pi, then a close above its top
            tops, sig = [], None
            for k in range(pi + 1, min(j2, n)):
                if tops and Cs[k] > min(tops):
                    sig = k
                    break
                if k - 2 > pi and Hs0[k] < Ls[k - 2]:
                    tops.append(Ls[k - 2])
            add_leg(sig, E, "1m IFVG after 0.5R")
        # 5m IFVG after entry
        g = t_ns[f:f + min(j2, n - 1) + 1] // (300 * 10**9)
        if len(g) > 3:
            starts = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
            ends = np.r_[starts[1:] - 1, len(g) - 1]
            H5 = np.maximum.reduceat(Hs0[:len(g)], starts)
            L5 = np.minimum.reduceat(Ls[:len(g)], starts)
            C5 = Cs[ends]
            tops, sig = [], None
            for q in range(len(starts)):
                if tops and C5[q] > min(tops):
                    sig = int(ends[q])
                    break
                if q >= 2 and H5[q] < L5[q - 2]:
                    tops.append(L5[q - 2])
            if sig is not None:
                add_leg(sig, max(Ls[:sig + 1].min() - TICK, S), "5m IFVG")
        rows.append(out)
    return pd.DataFrame(rows)


def simulate(out):
    f4._patch_loaders()
    nq = ne._load(ne.NQ_T, ne.NQ_E, "NQ", 2.0)
    es = ne._load(ne.ES_DIR / "trades_overnight_4_mes.csv", ne.ES_DIR / "entries.csv", "ES", 5.0)
    lead = {"NQ": ei.leader_taps(nq, ne.NQ_E, "S2"), "ES": ei.leader_taps(es, ne.ES_DIR / "entries.csv", "A_1m")}
    o_legs, o_size = mp.legs, mp.size_trades
    collected = []

    def legs_plus(adj, raw, fills, *a, **kw):
        L = o_legs(adj, raw, fills, *a, **kw)
        X = _adds_for_fills(adj, fills, kw.get("buf", 20.0))
        collected.append(X)
        return L.merge(X, on=["fvg_id", "entry_time"], how="left") if len(L) else L
    flat = f4._flat_legs(legs_plus)
    mp.size_trades = lambda L, b, one_micro="skip", fixed=None: _keep_cols(L, o_size(L, b, fixed=(4, f4.NO_CAP)))
    mp.legs = lambda adj, raw, fills, *a, **kw: flat(adj, raw, fills, *a, **{**kw, "breakeven": True,
                                                                             "runner": lambda fr, E, d: E + 2 * d})
    try:
        parts = [rb.normal_trades("NQ", set(nq.fvg_id), 2.0, True), rb.normal_trades("ES", set(es.fvg_id), 2.0, True)]
        for leader, fol in (("NQ", "ES"), ("ES", "NQ")):
            parts.append(ei.follower_trades(lead[leader], lead[fol], fol)[0]["matched"])
    finally:
        mp.legs, mp.size_trades = o_legs, o_size
    A = pd.concat(parts, ignore_index=True)
    A["kind"] = np.where(A.follower_rule.fillna("") != "", "follower", "own")
    A.to_csv(out / "base_trades_with_add_legs.csv", index=False)
    return A


def _keep_cols(L, T):
    extra = [c for c in L.columns if "|" in c]
    if not len(T) or not extra:
        return T
    key = ["fvg_id", "entry_time"]
    T = T[[c for c in T.columns if not c.startswith("_")]]
    return T.merge(L[key + extra], on=key, how="left")


def with_add(A, base, trigger, add_size):
    n_nq, n_es, frac, cap = BASES[base]
    T = k50.size(A, n_nq, n_es, frac, cap)
    if trigger is None:
        return T.assign(add_micros=0, add_pnl_usd=0.0)
    pts, risk, dd, before = (T[f"{trigger}|{x}"] for x in ("pts", "risk_pts", "dd_pts", "before_half"))
    n = T.micros
    if add_size == "1 each":
        na = pd.Series(1, index=T.index)
    elif add_size == "half the base size":
        na = np.maximum(1, n // 2)
    elif add_size == "same as the base size":
        na = n
    else:   # house money
        banked = T.k1 * (0.5 * T.stop_pts * T.pt - mp.COMM_RT)
        na = np.minimum(np.floor(banked / (risk * T.pt + mp.COMM_RT)), n).fillna(0).astype(int)
    base_open = np.where(before.fillna(False).astype(bool), T.risk_usd, 0.0)
    add_risk = na * (risk * T.pt + mp.COMM_RT)
    ok = pts.notna() & (base_open + add_risk <= cap) & (na > 0)
    na = np.where(ok, na, 0)
    add_pnl = np.where(ok, na * (pts.fillna(0) * T.pt - mp.COMM_RT), 0.0)
    eff_dd = (T.open_dd_pts * T.pt * T.micros + np.where(ok, na * (dd.fillna(0) * T.pt + mp.COMM_RT), 0.0)) / (T.pt * T.micros)
    return T.assign(add_micros=na, add_pnl_usd=add_pnl.round(2), base_pnl_usd=T.pnl_usd,
                    pnl_usd=(T.pnl_usd + add_pnl).round(2), open_dd_pts=eff_dd)


def run(out_dir=OUT, resim=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "base_trades_with_add_legs.csv"
    A = pd.read_csv(f, parse_dates=["entry_time", "exit1_time", "exit_time"]) if f.exists() and not resim else simulate(out)
    span = {"full": (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44,
            "pick": (k50.SPLIT - pd.Timestamp("2021-12-05")).days / 30.44,
            "check": (pd.Timestamp("2026-12-04") - k50.SPLIT).days / 30.44}
    rows, how = [], []
    sizes = ("1 each", "half the base size", "same as the base size", "house money")
    for base in BASES:
        combos = [(None, None)] + [(t, s) for t in TRIGGERS for s in sizes if not (t == "5m IFVG" and s == "house money")]
        for trig, sz in combos:
            T = with_add(A, base, trig, sz)
            name = f"{base}: " + ("no adds" if trig is None else f"add on {trig}, {sz}")
            r = {"plan": name, "sizing": base, "trigger": trig or "none", "add_size": sz or "-"}
            for p, g in (("full", T), ("pick", T[T.entry_time < k50.SPLIT]), ("check", T[T.entry_time >= k50.SPLIT])):
                s = k50.summary("", g, span[p])
                r.update({f"{p}_{k}": v for k, v in s.items() if k != "plan" and not k.startswith("usd_2")})
            added = T.add_micros > 0
            r.update({"trades_with_add": int(added.sum()),
                      "adds_green_pct": round(100 * (T.add_pnl_usd[added] > 0).mean(), 0) if added.any() else None,
                      "add_usd_total": round(T.add_pnl_usd.sum(), 0)})
            rows.append(r)
            T.to_csv(out / f"trades_{base}_{(trig or 'none').replace(' ', '_').replace('.', '')}_{(sz or '').replace(' ', '_')}.csv", index=False)
    G = pd.DataFrame(rows)
    G.to_csv(out / "all_add_rules.csv", index=False)
    picks = []
    for base in BASES:
        g = G[(G.sizing == base) & (G.pick_breaks == 0)].sort_values("pick_usd_per_month", ascending=False)
        picks += [g.iloc[0].plan, G[(G.sizing == base) & (G.trigger == "none")].iloc[0].plan]
    cols = ["plan", "trades_with_add", "adds_green_pct", "add_usd_total", "full_green_pct", "full_usd_per_month",
            "full_worst_dip_usd", "full_worst_month_usd", "full_breaks", "full_median_days_to_buffer",
            "full_pct_break_first", "pick_usd_per_month", "pick_worst_dip_usd", "pick_breaks", "check_usd_per_month",
            "check_worst_dip_usd", "check_breaks"]
    tabs = {"all_add_rules": G[cols], "out_of_sample_picks": G[G.plan.isin(picks)][cols]}
    pt._write(out, "Adding size mid-trade (50k, flat by 4 PM)", __doc__, tabs)
    return tabs


if __name__ == "__main__":
    import sys
    pd.set_option("display.width", 400)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.max_colwidth", 70)
    for k, t in run(resim="resim" in sys.argv).items():
        print(f"\n== {k} ==")
        print(t.to_string(index=False))
