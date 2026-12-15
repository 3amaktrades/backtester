"""The user's swings, copied from their chart indicator (Buyside / Sellside labels), and the first FVG tests redone on them.

Swing point (matches the 10 labels on the user's 15m screenshot of 2026-12-14 exactly):
  15m candle whose high is above the 2 candles before it and not below the 2 after it = swing high ("Buyside");
  low below the 2 before and not above the 2 after = swing low ("Sellside"). Known when the 2nd candle after closes.

Three kinds of swing, as drawn on the screenshot:
  A  "pivot to pivot": from a swing high to the next swing low (or low to high). When two highs come in a row,
     the higher one is used. On the chart: 9:45 AM high -> 12:30 PM low.
  B  "structure": one swing for as long as price keeps making lower highs (down) / higher lows (up). It ends when
     price trades above the last swing high of the move (down) / below the last swing low (up); the next swing
     starts from the move's lowest low / highest high. On the chart: 9:45 AM high -> 4:00 PM low.
  C  "latest high to latest low": the small A swings. Covered by A with no size filter.
Long or small: the swing counts as long from the minute price has moved X average daily ranges from its start
(X = 0 any size, 0.25, 0.5, 1), and never before the start is a confirmed swing point (A) or the swing is confirmed by
the break (B). So nothing uses hindsight.

Run: python -m backtester.studies.fvg_user_swings -> results/first_presented_fvg/user_swings/
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtester.studies import first_presented_fvg as base
from backtester.studies import first_presented_fvg_5m_target as tgt
from backtester.studies import first_presented_fvg_reaction as rea
from backtester.studies.first_presented_fvg_trade import stats

OUT = base.OUT / "user_swings"
SIZES = (0.0, 0.25, 0.5, 1.0)
TFP = 15


def pivots(M):
    """Swing points: (confirm minute, extreme minute, price, +1 high / -1 low), in time order."""
    s, e, hi, lo, _, _ = M.tf[TFP]
    out = []
    for k in range(2, len(s) - 2):
        for typ, v in ((1, hi), (-1, lo)):
            x = typ * v[k - 2:k + 3]
            if x[2] > x[0] and x[2] > x[1] and x[2] >= x[3] and x[2] >= x[4]:
                seg = (M.H if typ == 1 else M.L)[s[k]:e[k] + 1]
                j = s[k] + int(seg.argmax() if typ == 1 else seg.argmin())
                out.append((e[k + 2], j, v[k], typ))
    out.sort()
    return out


def legs_a(M, piv):
    """Alternating swing points; returns (dir, start idx, start price, confirm idx of start, idx end is known)."""
    alt = []
    for p in piv:
        if alt and alt[-1][3] == p[3]:
            if p[3] * (p[2] - alt[-1][2]) > 0:
                alt[-1] = p
        else:
            alt.append(p)
    return [(-a[3], a[1], a[2], a[0], b[0]) for a, b in zip(alt, alt[1:])]


def legs_b(M, piv):
    """Structure legs; returns (dir, start idx, start price, idx swing is known, idx it ended)."""
    H, L = M.H.tolist(), M.L.tolist()
    conf = {}
    for c, j, v, typ in piv:
        conf.setdefault(c, []).append((j, v, typ))
    d, st, sp, prot, out, known = -1, 0, H[0], H[0], [], 0
    ext_i, ext = 0, L[0]
    for i in range(1, M.n):
        if d == -1 and H[i] > prot or d == 1 and L[i] < prot:
            out.append([d, st, sp, known, i])
            d, st, sp, known = -d, ext_i, ext, i
            prot = ext                                  # the new swing's protected point is its start
            ext_i, ext = i, (H[i] if d == 1 else L[i])
        if d == -1 and L[i] < ext or d == 1 and H[i] > ext:
            ext_i, ext = i, (L[i] if d == -1 else H[i])
        for j, v, typ in conf.get(i, ()):
            if j > st and typ == -d:                    # a new lower high (down) / higher low (up)
                prot = v
    return [tuple(x) for x in out[1:]]


def long_from(M, legs, X):
    """Keep swings that reach X average days from their start before they end; ic = first such minute."""
    out = []
    for d, i0, p0, known, iend in legs:
        a = max(known, i0 + 1)
        if a >= iend:
            continue
        A = M.A[a]
        if not np.isfinite(A):
            continue
        mv = d * ((M.H if d == 1 else M.L)[a:iend] - p0)
        hit = np.flatnonzero(mv >= X * A) if X > 0 else np.array([0])
        if hit.size:
            out.append((d, i0, p0, a + int(hit[0]), iend))
    return out


def label(kind, X):
    return f"{kind} {'any size' if X == 0 else f'{X:g} day+'}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev, ct, re, tr, info = [], [], [], [], []
    for sym in ("NQ", "ES"):
        M = base.Market(sym)
        piv = pivots(M)
        raw = {"A pivot to pivot": legs_a(M, piv), "B structure": legs_b(M, piv)}
        for k, v in raw.items():
            sz = np.array([d * (((M.L if d == -1 else M.H)[i0:e].min() if d == -1 else M.H[i0:e].max()) - p)
                           / M.A[min(e, M.n - 1)] for d, i0, p, _, e in v if e > i0 and np.isfinite(M.A[min(e, M.n - 1)])])
            info.append({"market": sym, "swing": k, "swings": len(v), "per_month": round(len(v) / 60, 1),
                         "median_size_%_day": round(100 * np.median(sz), 1),
                         **{f"reach_{x:g}_day_%": round(100 * (sz >= x).mean(), 1) for x in SIZES[1:]}})
        sets = [(label(k, X), long_from(M, v, X)) for k, v in raw.items() for X in SIZES]
        base.N_CTRL = 10                                # fewer plain-price zones per tap: A swings give many taps
        e, c = base.study(sym, M, sets, tfs=(15,), main_size="all")
        ev.append(e)
        ct.append(c)
        for lab, legs in sets:
            r = rea.run(sym, M, legs).assign(swing=lab)
            re.append(r)
            t, _ = tgt.run(sym, M, legs)
            tr.append(t.assign(swing=lab))
        print(pd.DataFrame(info).to_string(), flush=True)
    ev, ct, re, tr = (pd.concat(x, ignore_index=True) for x in (ev, ct, re, tr))
    ev.to_parquet(OUT / "all_gaps.parquet")
    ct.to_parquet(OUT / "plain_price_zones.parquet")
    re.to_csv(OUT / "first_reaction_taps.csv", index=False)
    tr.to_parquet(OUT / "all_trades.parquet")
    pd.DataFrame(info).to_csv(OUT / "swing_counts.csv", index=False)
    summarize(ev, ct, re, tr)


def summarize(ev, ct, re, tr):
    for df in (ev, ct):
        for c in ("tapped", "ran_through", "fresh", "dead"):
            df[c] = df[c].fillna(False).astype(bool)
    ev = ev.rename(columns={"swing_size_adr": "swing"})
    ct = ct.rename(columns={"swing_size_adr": "swing"})
    f1 = ev[(ev.gap_number == 1) & ~ev.dead & ev.fresh]
    T = {}
    T["first_gap"] = base.table(f1, ["swing", "market"])
    T["first_gap_nq_es"] = base.table(f1.assign(market="NQ+ES"), ["swing", "market"])
    T["plain_price_nq_es"] = base.table(ct.assign(market="NQ+ES"), ["swing", "market"])
    life = ev[ev.gap_number == 1].groupby(["swing", "market"]).agg(
        swings_with_gap=("leg", "size"), closed_through_before_long=("dead", "mean"),
        tapped_before_long=("fresh", lambda x: 1 - x.mean())).round(3).reset_index()
    T["before_swing_is_long"] = life
    m = ev[~ev.dead & ev.fresh].copy()
    m["which_gap"] = m.gap_number.map(lambda n: {1: "1st", 2: "2nd", 3: "3rd"}.get(n, "4th or later"))
    T["first_vs_later_gaps_nq_es"] = base.table(m.sort_values("gap_number").assign(market="NQ+ES"),
                                                ["swing", "which_gap"])
    order = [s[0] for s in base.SESS] + ["Other hours"]
    z = f1[f1.tapped].assign(o=lambda q: q.tap_session.map(order.index)).sort_values(["swing", "o"])
    T["by_tap_session_nq_es"] = base.table(z.assign(market="NQ+ES"), ["swing", "tap_session"]).drop(
        columns=["median_bounce_pts", "median_drawdown_pts"])
    T["by_tap_session"] = base.table(z, ["swing", "market", "tap_session"])
    T["first_reaction"] = pd.DataFrame(
        [{"swing": k[0], "market": k[1], **rea.block(g)} for k, g in re.groupby(["swing", "market"])]
        + [{"swing": k, "market": "NQ+ES", **rea.block(g)} for k, g in re.groupby("swing")])
    rows = []
    for (sw, s, t), g in tr.groupby(["swing", "stop", "target"]):
        for m_, x in [("NQ+ES", g)] + list(g.groupby("market")):
            a, b = x[x.year < 2025], x[x.year >= 2025]
            rows.append({"swing": sw, "market": m_, "stop": s, "target": t, **stats(x),
                         "luck_win_%": round(100 * x.fair.mean(), 1),
                         "avg_R_2021_24": round(a.R.mean(), 3), "avg_R_2025_26": round(b.R.mean(), 3)})
    T["trades"] = pd.DataFrame(rows)
    for n, t in T.items():
        t.to_csv(OUT / f"{n}.csv", index=False)
    return T


if __name__ == "__main__":
    import sys
    if "--tables" in sys.argv:
        summarize(pd.read_parquet(OUT / "all_gaps.parquet"), pd.read_parquet(OUT / "plain_price_zones.parquet"),
                  pd.read_csv(OUT / "first_reaction_taps.csv"), pd.read_parquet(OUT / "all_trades.parquet"))
    else:
        main()
