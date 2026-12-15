"""First reaction off the first presented FVG of a long swing, and does it run to another FVG? (NQ, ES)

Same events as first_presented_fvg.py: swing of 1+ average daily range (ADR), first 15m gap, untouched when the
swing became long, first tap afterwards. Entry price E = near edge (or the open if price jumped past it).

- First reaction: furthest move in the swing's direction from E, ending when price comes back to E after moving at
  least 5% of a day's range, or when price trades beyond the gap's far edge, or after 5 trading days. Less than 5% of
  a day's range = "no reaction". The tap minute only counts against. A minute that makes the 5% and breaks the far
  edge counts as no reaction.
- Next FVG: nearest opposing 15m gap left behind on the way back to the first gap (between the swing's extreme and
  the tap), still untouched at the tap. Does the first reaction reach it? Does price reach it before going the same
  distance against (coin flip = about 50%)?
- Turn at the next FVG: once price reaches it (within 5 trading days of the tap), does price turn back 10% of a day's
  range before going 10% past its near edge (coin flip = about 50%)?
- On an older FVG: the first gap overlaps a same-direction 1h / 4h gap finished before the swing began and not closed
  through by then.

Run:  python -m backtester.studies.first_presented_fvg_reaction -> results/first_presented_fvg/first_reaction/
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtester.studies.first_presented_fvg import OUT, SESS, AFTER_DAYS, Market, pct, session

DIR, TF, MINR, BIG = OUT / "first_reaction", 15, 0.05, 10 ** 9


def first(x):
    z = np.flatnonzero(x)
    return int(z[0]) if z.size else BIG


def race(M, d, i, level, dist, stop):
    """From minute i: does price go dist from level in direction d before dist against it?"""
    fav = d * ((M.H if d == 1 else M.L)[i:stop] - level)
    adv = -d * ((M.L if d == 1 else M.H)[i:stop] - level)
    fav[0] = 0
    g, b = first(fav >= dist), first(adv >= dist)
    return np.nan if g == b == BIG else float(g < b)


def on_older_gap(M, d, i0, bot, top, tf):
    s, e, hi, lo, end_c, pos = M.tf[tf]
    k1 = pos[i0]                                        # candles finished before the swing's candle
    k = np.arange(max(2, pos[M.day_start[max(M.dayno[i0] - 60, 0)]]), k1)
    b, t = (hi[k - 2], lo[k]) if d == 1 else (hi[k], lo[k - 2])
    for q in k[(t > b) & (b <= top) & (t >= bot)]:
        far = hi[q - 2] if d == 1 else lo[q - 2]
        c = M.C[e[q + 1:k1]]
        if not (d * (c - far) < 0).any():
            return True
    return False


def run(sym, M=None, legs=None):
    M = M or Market(sym)
    rows = []
    for li, leg in enumerate(M.legs(1.0) if legs is None else legs):
        g = M.gaps(TF, leg)
        if not g:
            continue
        bot, top, f = g[0]
        r = M.measure(TF, leg, bot, top, f)
        if r["dead"] or not r["fresh"] or not r["tapped"]:
            continue
        d, i0, p0, ic, _ = leg
        A, t, E = M.A[ic], r["tap_i"], r["entry"]
        stop = M.day_limit(t, AFTER_DAYS)
        far = bot if d == 1 else top
        fav = d * ((M.H if d == 1 else M.L)[t:stop] - E)
        against = (M.L if d == 1 else M.H)[t:stop]
        fav[0] = 0
        brk = first(d * (against - far) < 0)
        st = first(fav >= MINR * A)
        x = {"market": sym, "leg": li, "direction": "up" if d == 1 else "down", "tap_time": M.ny[t],
             "tap_session": session(M.mod[t]), "entry": E - M.off[t], "gap_pts": top - bot, "adr_pts": A,
             "reacted": st < brk, "race_0.25": r["race_0.25"]}
        end = t
        if x["reacted"]:
            back = first(d * (against[st + 1:] - E) <= 0)
            end_k = min(brk, st + 1 + back if back < BIG else BIG, len(fav) - 1)
            pk = int(fav[:end_k + 1].argmax())
            if pk == end_k and end_k > st and end_k in (brk, st + 1 + back):   # order inside the last minute unknown
                pk = int(fav[:end_k].argmax())
            end = t + pk
            x.update(reaction_pts=fav[pk], reaction_adr=fav[pk] / A, minutes_to_top=pk,
                     drawdown_pts=max(0.0, (-d * (against[:pk + 1] - E)).max()))
        # nearest untouched opposing gap above (below) the tap
        s, e, hi, lo, _, pos = M.tf[TF]
        ext_i = i0 + int((M.H[i0:t].argmax() if d == 1 else M.L[i0:t].argmin()))
        k = np.arange(pos[ext_i] + 1, pos[t] + 1)
        k = k[(e[k] < t)]
        best = None
        for q in k:
            b, u = (hi[q], lo[q - 2]) if d == 1 else (hi[q - 2], lo[q])
            near, fr = (b, u) if d == 1 else (u, b)
            if u <= b or d * (near - E) <= 0:
                continue
            seg = M.H[e[q] + 1:t + 1] if d == 1 else M.L[e[q] + 1:t + 1]
            if seg.size and (seg.max() >= near if d == 1 else seg.min() <= near):
                continue
            if best is None or d * (near - best[0]) < 0:
                best = (near, fr)
        x["has_next_fvg"] = best is not None
        if best:
            near, fr = best
            D = d * (near - E)
            x.update(next_fvg_near=near - M.off[t], next_fvg_far=fr - M.off[t], next_fvg_dist_pts=D,
                     next_fvg_dist_adr=D / A, race_to_next_fvg=race(M, d, t, E, D, stop))
            got = x["reacted"] and x["reaction_pts"] >= D
            x["first_reaction_reached"] = got
            x["first_reaction_filled"] = bool(x["reacted"] and x["reaction_pts"] >= d * (fr - E))
            j = first(fav >= D)
            if j < BIG:
                x["turned_at_next_fvg"] = race(M, -d, t + j, near, 0.1 * A, M.day_limit(t + j, AFTER_DAYS))
        for tf in (60, 240):
            x[f"on_older_{tf}"] = on_older_gap(M, d, i0, bot, top, tf)
        rows.append(x)
    return pd.DataFrame(rows)


def block(g):
    r, n = g[g.reacted], g[g.has_next_fvg]
    return {"taps": len(g), "reacted_%": pct(g.reacted), "reaction_pts_25pct": r.reaction_pts.quantile(.25),
            "reaction_pts_median": r.reaction_pts.median(), "reaction_pts_75pct": r.reaction_pts.quantile(.75),
            "reaction_%_of_day_median": round(100 * r.reaction_adr.median(), 1),
            "all_taps_10%_day": pct(g.reaction_adr.fillna(0) >= .1), "all_taps_25%_day": pct(g.reaction_adr.fillna(0) >= .25),
            "all_taps_50%_day": pct(g.reaction_adr.fillna(0) >= .5),
            "minutes_to_top_median": r.minutes_to_top.median(), "drawdown_pts_median": r.drawdown_pts.median(),
            "has_next_fvg": len(n), "next_fvg_dist_pts_median": n.next_fvg_dist_pts.median(),
            "next_fvg_dist_%_day": round(100 * n.next_fvg_dist_adr.median(), 1),
            "first_reaction_reached_%": pct(n.first_reaction_reached), "reached_when_reacted_%": pct(n[n.reacted].first_reaction_reached),
            "first_reaction_filled_%": pct(n.first_reaction_filled),
            "reach_before_same_dist_against_%": pct(n.race_to_next_fvg), "n_turn": int(n.turned_at_next_fvg.notna().sum()),
            "turned_at_next_fvg_%": pct(n.turned_at_next_fvg), "fair_race_0.25_%": pct(g["race_0.25"])}


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    df = pd.concat([run(s) for s in ("NQ", "ES")], ignore_index=True)
    df.to_csv(DIR / "all_taps.csv", index=False)
    out = [("market", k, g) for k, g in df.groupby("market")] + [("all", "NQ+ES", df)]
    for c in ("on_older_60", "on_older_240", "direction"):
        out += [(c, k, g) for k, g in df.groupby(c)]
    out += [("session", s[0], df[df.tap_session == s[0]]) for s in SESS] + [("session", "Other hours", df[df.tap_session == "Other hours"])]
    n = df[df.has_next_fvg].copy()
    n["near"] = pd.cut(n.next_fvg_dist_adr, [0, .05, .1, .2, 9], labels=["under 5% of day", "5-10%", "10-20%", "20%+"])
    out += [("next_fvg_distance", k, g) for k, g in n.groupby("near", observed=True)]
    T = pd.DataFrame([{"split": a, "group": b, **block(g)} for a, b, g in out])
    T.to_csv(DIR / "summary.csv", index=False)
    print(T.round(1).T.to_string())
    return df


if __name__ == "__main__":
    main()
