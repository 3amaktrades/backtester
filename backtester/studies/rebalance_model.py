"""Rebalance model, reversal version (ETI), turned into exact rules and tested on NQ and ES 1-minute data.

Long setup (shorts are the mirror image: equal highs, sweep up, target a gap below):
  1. Swing low: 1m candle whose low is below the 2 candles before it and not above the 2 after it
     (known when the 2nd candle after closes).
  2. Tight cluster: at least NEED swing lows that are still unswept, next to each other in time, all within TOL of a
     day range of each other, each within GAP minutes of the one before, whole cluster within SPAN minutes.
  3. Sweep: the first 1m candle that trades 1 tick below the lowest low of the cluster, within WAIT minutes of the
     cluster's last low being confirmed, same trading day.
  4. Drop (manipulation leg) = from the highest high between the cluster's last low and the sweep candle, down to
     the lowest low so far. Clean sweep = the drop leaves 1..MAXF bearish 1m FVGs, goes no more than DEPTH of a day
     range below the cluster, and taps an untouched bullish 5m / 15m / 1h / 4h FVG (key level, if KEY).
  5. Entry: first 1m close above the top of the highest bearish FVG of the drop, within ENTRY_WAIT minutes of the
     sweep. If that whole FVG sits in the lower half of the drop and CISD is on, the close must also be above the
     CISD level (open of the first candle of the last run of down candles into the low). Entry at that close.
  6. Stop: 1 tick below the drop's low. Target: bottom of the nearest untouched bearish 5m+ FVG above the entry whose
     bottom is no more than TGT_ABOVE of a day range above the drop's start (the cluster's high). None -> no trade.
     If MIN_R > 0, skip trades whose target is closer than MIN_R times the stop.
  7. Flat by 4 PM ET. No entries 4 PM - 6 PM. One trade at a time per market.
  The target gap must be formed before the drop started and sit at or above the cluster's lowest low.
Confluence test (user's list of 8): each rule is switched off one at a time from the full model ("main without"),
and switched on alone on top of "no confluences" ("only"). 1 full sweep (off = taking any one low is enough),
2 small leg, 3 key level (also: FVG or session low = previous day, Asia, London, premarket low), 4 upper half/CISD,
5 target right above, 6 tight cluster, 7 aim at the 2nd stacked gap instead of the first, 8 invert the last-formed
FVG instead of the one closest to the target.
Fills: target needs 1 tick through; stop and 4 PM exits get 1 tick slippage; a candle that hits both counts as the
stop; $0.62 a side per micro. "Day range" = average daily range of the last 14 full days.

Run: python -m backtester.studies.rebalance_model -> results/rebalance_model/
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.studies.first_presented_fvg import Market, session
from backtester.studies.first_presented_fvg_trade import COMM, PT, TICK

OUT = Path("results/rebalance_model")
HTF = (5, 15, 60, 240)
MAIN = dict(NEED=3, TOL=0.02, GAP=15, SPAN=45, WAIT=60, DEPTH=0.10, MAXF=2, KEY="fvg", CISD=True,
            ENTRY_WAIT=60, TGT_ABOVE=0.05, MIN_R=0.0, FULL=True, TARGET_N=1, ENTRY_FVG="closest to target")
# no confluences: any 2 lows within 5% / 30 min, any sweep of one low, any drop, no key level, no CISD, any target above
BARE = dict(NEED=2, TOL=0.05, GAP=30, SPAN=90, DEPTH=99.0, MAXF=99, KEY="none", CISD=False, TGT_ABOVE=99.0, FULL=False)
RULES = {   # each confluence of the list, as the settings that switch it on
    "1 full sweep": dict(FULL=True),
    "2 small sweep leg (1-2 FVGs, max 10% deep)": dict(MAXF=2, DEPTH=0.10),
    "3 key level (5m+ FVG)": dict(KEY="fvg"),
    "4 entry in upper half or CISD": dict(CISD=True),
    "5 target right above cluster": dict(TGT_ABOVE=0.05),
    "6 tight cluster (3+ lows, 2%, 15/45 min)": dict(NEED=3, TOL=0.02, GAP=15, SPAN=45),
}
VARIANTS = {"main (all of 1-6)": {}, "no confluences": BARE}
for r, ch in RULES.items():
    VARIANTS["main without " + r] = {k: BARE[k] for k in ch}
for r, ch in RULES.items():
    VARIANTS["only " + r] = {**BARE, **ch}
VARIANTS.update({
    "main, key level FVG or session low": dict(KEY="fvg+session"),
    "main, 7 aim at 2nd stacked gap": dict(TARGET_N=2),
    "main, 8 invert the last-formed FVG": dict(ENTRY_FVG="last formed"),
    "main, 2+ lows": dict(NEED=2),
    "main, cluster 1% tight": dict(TOL=0.01),
    "main, cluster 3% tight": dict(TOL=0.03),
    "main, sweep max 20% deep": dict(DEPTH=0.20),
    "main, up to 3 FVGs": dict(MAXF=3),
    "main, target at least 1R": dict(MIN_R=1.0),
})
LEVELS = 18                                     # look-ahead tables reach 2^18 minutes (~6 months)


class FirstBelow:
    """first index j >= s with x[j] <= level, for many queries at once (n = never)."""

    def __init__(self, x):
        self.n = len(x)
        x = x.astype(np.float32)
        self.t = [x]
        for p in range(1, LEVELS):
            a, w = self.t[-1], 1 << (p - 1)
            b = np.full(self.n, np.inf, np.float32)
            b[:self.n - w] = a[w:]
            self.t.append(np.minimum(a, b))

    def __call__(self, s, level):
        s = np.asarray(s, np.int64).copy()
        level = np.asarray(level, np.float32)
        for p in range(LEVELS - 1, -1, -1):
            ok = s < self.n
            m = np.zeros(len(s), bool)
            m[ok] = self.t[p][s[ok]] > level[ok]
            s[m] += 1 << p
        ok = s < self.n
        hit = np.zeros(len(s), bool)
        hit[ok] = self.t[0][s[ok]] <= level[ok]
        return np.where(hit, s, self.n)


class Frame:
    """One direction of one market; shorts use negated prices so every rule is written for longs."""

    def __init__(self, M, d, lows=None, highs=None):
        self.M, self.d = M, d
        if d == 1:
            self.O, self.H, self.L, self.C = M.O, M.H, M.L, M.C
        else:
            self.O, self.H, self.L, self.C = -M.O, -M.L, -M.H, -M.C
        n = M.n
        self.below = lows or FirstBelow(self.L)
        self.above = highs or FirstBelow(-self.H)   # first H >= x  <=>  first -H <= -x
        L = self.L
        k = np.arange(2, n - 2)
        piv = (L[k] < L[k - 1]) & (L[k] < L[k - 2]) & (L[k] <= L[k + 1]) & (L[k] <= L[k + 2])
        self.pk = k[piv]
        self.pv = L[self.pk]
        self.pbreak = self.below(self.pk + 1, self.pv - TICK)
        bull, bear = [], []
        for tf in HTF:
            s, e = M.tf[tf][0], M.tf[tf][1]
            hi, lo = np.maximum.reduceat(self.H, s), np.minimum.reduceat(self.L, s)
            q = np.arange(2, len(s))
            same = M.dayno[s[q - 2]] == M.dayno[s[q]]
            b = q[(lo[q] > hi[q - 2]) & same]
            bull.append(np.c_[hi[b - 2], lo[b], e[b], np.full(len(b), tf)])
            b = q[(hi[q] < lo[q - 2]) & same]
            bear.append(np.c_[hi[b], lo[b - 2], e[b], np.full(len(b), tf)])
        bull, bear = np.vstack(bull), np.vstack(bear)
        # bull key levels: [bottom, top, formed, tf, first touch (low reaches top)]
        bt = self.below(bull[:, 2].astype(np.int64) + 1, bull[:, 1])
        self.bull = np.c_[bull, bt]
        # bear targets: [bottom, top, formed, tf, first touch (high reaches bottom)]
        at = self.above(bear[:, 2].astype(np.int64) + 1, -bear[:, 0])
        self.bear = np.c_[bear, at]
        # session lows (highs for shorts): previous day, Asia 8PM-12AM, London 2-5AM, premarket 8-9:30
        ses = []
        for a, b in zip(M.day_start[:-1], M.day_start[1:]):
            ses.append((a, b - 1, -1))
            for s0, s1 in ((1200, 1440), (120, 300), (480, 570)):
                w = np.flatnonzero((M.mod[a:b] >= s0) & (M.mod[a:b] < s1))
                if w.size:
                    ses.append((a + w[0], a + w[-1], -s0))
        ses = np.array(ses)
        lv = np.array([self.L[x:y + 1].min() for x, y, _ in ses])
        st = self.below(ses[:, 1] + 1, lv)
        self.sess = np.c_[lv, lv, ses[:, 1], ses[:, 2], st]
        o = np.argsort(self.bull[:, 4])
        self.bull = self.bull[o]
        o = np.argsort(self.bear[:, 2])
        self.bear = self.bear[o]


def _has(g, a, j):
    return bool(((g[:, 4] >= a) & (g[:, 4] <= j) & (g[:, 2] < a)).any())


def day_cut(M):
    """Index of the first bar at/after 4 PM ET in each bar's trading day (end of day if none)."""
    cut = np.empty(M.n, np.int64)
    for a, b in zip(M.day_start[:-1], M.day_start[1:]):
        w = np.flatnonzero((M.mod[a:b] >= 960) & (M.mod[a:b] < 1080))
        cut[a:b] = a + w[0] if w.size else b
    return cut


def clusters(F, P):
    """(lowest low, first bar, last bar, confirm bar, n lows, sweep bar) for each sweep, latest cluster wins."""
    M = F.M
    pk, pv, pb = F.pk, F.pv, F.pbreak
    out = {}
    lo_j = 0
    for i in range(len(pk)):
        k, c = pk[i], pk[i] + 2
        A = M.A[k]
        if not np.isfinite(A):
            continue
        tol = P["TOL"] * A
        while lo_j < i and pk[lo_j] < k - P["SPAN"]:
            lo_j += 1
        mx = mn = pv[i]
        cnt, last_k, first, mem = 1, k, i, [i]
        for j in range(i - 1, lo_j - 1, -1):
            if pb[j] <= c:                          # already swept: not standing
                continue
            if last_k - pk[j] > P["GAP"]:
                break
            nmx, nmn = max(mx, pv[j]), min(mn, pv[j])
            if nmx - nmn > tol:
                break
            mx, mn, cnt, last_k, first = nmx, nmn, cnt + 1, pk[j], j
            mem.append(j)
        if cnt < P["NEED"]:
            continue
        sw = int(min(pb[j] for j in mem if pv[j] == mn)) if P["FULL"] else int(min(pb[j] for j in mem))
        if sw >= M.n or sw - c > P["WAIT"] or M.dayno[sw] != M.dayno[k]:
            continue
        trig = mn if P["FULL"] else min(pv[j] for j in mem if pb[j] == sw)
        out[sw] = (trig, pk[first], k, c, cnt, sw, mn)
    return sorted(out.values(), key=lambda z: z[5])


def setups(F, P, cut):
    M, d = F.M, F.d
    O, H, L, C = F.O, F.H, F.L, F.C
    rows = []
    for lvl, k0, k1, c, cnt, sw, mn in clusters(F, P):
        A = M.A[sw]
        a = k1 + int(H[k1:sw + 1].argmax())         # start of the drop: last high of the accumulation
        top_acc = H[a]
        end = min(sw + P["ENTRY_WAIT"] + 1, cut[sw])
        why, entry = "no entry in time", None
        for j in range(sw, end):
            b = a + int(L[a:j + 1].argmin())
            low = L[b]
            if lvl - low > P["DEPTH"] * A:
                why = "sweep too deep"
                break
            q = np.arange(a + 2, j + 1)
            q = q[H[q] < L[q - 2]]
            if len(q) > P["MAXF"]:
                why = "too many FVGs"
                break
            if not len(q):
                continue
            ftop = L[q - 2].max() if P["ENTRY_FVG"] == "closest to target" else L[q[-1] - 2]
            if C[j] <= ftop:
                continue
            eq = (top_acc + low) / 2
            cisd = None
            if P["CISD"] and ftop <= eq:
                r = b
                while r > a and not C[r] < O[r]:
                    r -= 1
                while r > a and C[r - 1] < O[r - 1]:
                    r -= 1
                cisd = O[r]
                if C[j] <= cisd:
                    continue
            hf, hs_ = _has(F.bull, a, j), _has(F.sess, a, j)
            key = "FVG" if hf else "session" if hs_ else ""
            if P["KEY"] == "fvg" and not hf or P["KEY"] == "fvg+session" and not key:
                why = "no key level tapped"
                break
            entry = (j, b, low, ftop, len(q), cisd, key, ftop > eq)
            break
        base = {"market": M.sym, "direction": "long" if d == 1 else "short", "sweep_time": M.ny[sw],
                "sweep_session": session(M.mod[sw]), "year": M.ny[sw].year, "lows_in_cluster": cnt,
                "cluster_minutes": int(k1 - k0)}
        if entry is None:
            rows.append({**base, "status": why})
            continue
        j, b, low, ftop, nf, cisd, key, upper = entry
        E = C[j]
        S = low - TICK
        risk = E - S
        g = F.bear
        ok = (g[:, 2] < a) & (g[:, 4] > j) & (g[:, 0] > E + TICK) & (g[:, 0] >= mn)
        cand = g[ok][np.argsort(g[ok][:, 0])]
        if not len(cand) or cand[0, 0] > top_acc + P["TGT_ABOVE"] * A:
            rows.append({**base, "status": "no target gap"})
            continue
        if len(cand) < P["TARGET_N"]:
            rows.append({**base, "status": "no 2nd gap"})
            continue
        z = cand[P["TARGET_N"] - 1]
        T = z[0]
        if (T - E) < P["MIN_R"] * risk:
            rows.append({**base, "status": "target too close"})
            continue
        stop_at = cut[j]
        hs = F.below(np.array([j + 1]), np.array([S]))[0]
        ht = F.above(np.array([j + 1]), np.array([-(T + TICK)]))[0]
        if hs >= stop_at and ht >= stop_at:
            x, res, xj = C[stop_at - 1] - TICK, "4 PM exit", stop_at - 1
        elif hs <= ht:
            x, res, xj = min(S, O[hs]) - TICK, "stop", hs
        else:
            x, res, xj = T, "target", ht
        pts = x - E
        usd = pts * PT[M.sym] - 2 * COMM
        dd = min(risk, max(0.0, E - L[j + 1:xj + 1].min())) if xj > j else 0.0
        o = M.off[j]
        rows.append({**base, "status": "trade", "fill_time": M.ny[j], "entry_session": session(M.mod[j]),
                     "exit_time": M.ny[xj], "exit_i": xj, "fill_i": j,
                     "entry": d * E - o, "stop": d * S - o, "target": d * T - o, "target_gap_tf_min": int(z[3]),
                     "risk_pts": risk, "target_pts": T - E, "target_R": (T - E) / risk,
                     "sweep_depth_pts": lvl - low, "drop_fvgs": nf, "used_cisd": cisd is not None,
                     "all_lows_taken": bool(low < mn), "key_level": key or "none", "entry_fvg_in_upper_half": bool(upper),
                     "target_made_by_cluster": bool(k0 <= z[2] <= a),
                     "result": res, "pts": pts, "usd_per_micro": usd, "gross_R": pts / risk,
                     "R": usd / (risk * PT[M.sym]), "drawdown_R": dd / risk, "minutes": int(xj - j),
                     "luck_win_%": 100 * risk / (risk + T - E)})
    return rows


def one_at_a_time(t):
    t = t.sort_values("fill_i")
    keep, busy = [], -1
    for fi, xi in zip(t.fill_i, t.exit_i):
        keep.append(fi > busy)
        if fi > busy:
            busy = xi
    return t[np.array(keep, bool)]


def stats(t):
    n = len(t)
    if not n:
        return {"trades": 0}
    t = t.sort_values("fill_time")
    eq = np.r_[0, t.R.cumsum()]
    w, l = t.R[t.R > 0].sum(), -t.R[t.R < 0].sum()
    a, b = t[t.year < 2025], t[t.year >= 2025]
    return {"trades": n, "per_month": round(n / 60, 1), "win_%": round(100 * (t.R > 0).mean(), 1),
            "luck_win_%": round(t["luck_win_%"].mean(), 1), "avg_R": round(t.R.mean(), 3),
            "avg_R_+-": round(1.96 * t.R.std() / np.sqrt(n), 3) if n > 1 else np.nan,
            "avg_R_before_costs": round(t.gross_R.mean(), 3), "total_R": round(t.R.sum(), 1),
            "profit_factor": round(w / l, 2) if l else np.nan, "worst_drawdown_R": round((np.maximum.accumulate(eq) - eq).max(), 1),
            "median_stop_pts": t.risk_pts.median(), "median_target_R": round(t.target_R.median(), 2),
            "trades_2022_24": len(a), "avg_R_2022_24": round(a.R.mean(), 3) if len(a) else np.nan,
            "win_%_2022_24": round(100 * (a.R > 0).mean(), 1) if len(a) else np.nan,
            "trades_2025_26": len(b), "avg_R_2025_26": round(b.R.mean(), 3) if len(b) else np.nan,
            "win_%_2025_26": round(100 * (b.R > 0).mean(), 1) if len(b) else np.nan}


def slug(name):
    return "".join(c if c.isalnum() else "_" for c in name)


def main(syms=("NQ", "ES")):
    """Each (market, version) is saved in parts/ as soon as it is done, so an interrupted run picks up where it was."""
    (OUT / "parts").mkdir(parents=True, exist_ok=True)
    for sym in syms:
        todo = [n for n in VARIANTS if not (OUT / "parts" / f"{sym}__{slug(n)}.parquet").exists()]
        if not todo:
            continue
        M = Market(sym)
        cut = day_cut(M)
        f1 = Frame(M, 1)
        frames = [f1, Frame(M, -1, lows=f1.above, highs=f1.below)]
        print(sym, "loaded", flush=True)
        for name in todo:
            P = {**MAIN, **VARIANTS[name]}
            r = pd.DataFrame([x for F in frames for x in setups(F, P, cut)]).assign(version=name)
            tr = r[r.status == "trade"]
            if len(tr):
                r = pd.concat([r[r.status != "trade"], one_at_a_time(tr)], ignore_index=True)
            r.to_parquet(OUT / "parts" / f"{sym}__{slug(name)}.parquet")
            print(sym, name, (r.status == "trade").sum(), round(r.loc[r.status == "trade", "R"].mean(), 3), flush=True)


def collect():
    a = pd.concat([pd.read_parquet(f) for f in sorted((OUT / "parts").glob("*.parquet"))], ignore_index=True)
    a.to_parquet(OUT / "all_setups.parquet")
    return a


def report(a):
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 300)
    t = a[a.status == "trade"]
    order = list(VARIANTS)
    rows = []
    for v in order:
        for m in ("NQ+ES", "NQ", "ES"):
            x = t[(t.version == v) & ((t.market == m) | (m == "NQ+ES"))]
            rows.append({"version": v, "market": m, **stats(x)})
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "versions.csv", index=False)
    print(G.to_string())
    main_t = t[t.version == "main (all of 1-6)"]
    main_t.drop(columns=["fill_i", "exit_i"]).to_csv(OUT / "main_trades.csv", index=False)
    funnel = a[a.version.isin(["main (all of 1-6)", "no confluences"])].groupby(
        ["version", "market", "status"]).size().unstack(fill_value=0)
    funnel.to_csv(OUT / "what_happened_to_each_sweep.csv")
    print(funnel)
    for col in ("entry_session", "year", "direction", "result", "used_cisd", "target_gap_tf_min", "all_lows_taken", "key_level", "entry_fvg_in_upper_half", "target_made_by_cluster", "lows_in_cluster", "drop_fvgs"):
        rows = []
        for v in ("main (all of 1-6)", "no confluences"):
            x = t[t.version == v]
            for k, g in x.groupby(col):
                rows.append({"version": v, col: k, **stats(g)})
        pd.DataFrame(rows).to_csv(OUT / f"by_{col}.csv", index=False)
        print(pd.DataFrame(rows)[["version", col, "trades", "win_%", "luck_win_%", "avg_R", "avg_R_+-"]].to_string())


if __name__ == "__main__":
    import sys
    if "--report" in sys.argv:
        report(collect())
    else:
        main([x for x in ("NQ", "ES") if x in sys.argv] or ("NQ", "ES"))
