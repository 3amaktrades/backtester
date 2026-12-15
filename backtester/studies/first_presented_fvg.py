"""How responsive is the FIRST presented FVG of a long swing? (NQ and ES, 1-minute data)

Long swing (leg): price moves at least X average daily ranges (ADR, last 14 full days) away from a low/high before
turning back by that much. X = 0.5 / 1 / 1.5 / 2, main = 1. The leg is only "long" from the minute it has covered X,
so nothing is measured before that minute (before it, you could not know the swing would be a long one).

First presented FVG: first 3-candle gap in the leg's direction whose first candle is the candle of the swing low/high
or later. Gaps on 5m / 15m / 1h / 4h candles (main 15m). Gap number 2, 3, ... of the same leg are kept as comparison.

Come-back (tap): first 1-minute bar that trades at the near edge after the leg is long and the gap is finished,
within 20 trading days. "fresh" = nothing traded in the gap between its third candle and the leg becoming long.
Gaps already closed through before the leg was long are dropped (dead).

After the tap (entry price = near edge, or the open if price jumped past it; 5 trading days maximum):
- race_X: does price go X ADR in the leg's direction before X ADR against it? A coin flip gives about 50%.
- ran_through: a candle (same timeframe as the gap) closes beyond the far edge.
- bounce: furthest move in the leg's direction before that close; drawdown: worst move against before that furthest point.
- new_extreme: the leg's high/low is taken before its starting point. coin_new_extreme = what pure distance predicts.
On the tap minute only the move against is counted; a minute that hits both sides counts as against.

Plain-price comparison ("no gap"): for every tapped fresh first gap, same-width zones at the same depth of OTHER legs
of the same market, with the same rules, not overlapping that leg's own first gap.

Run:  python -m backtester.studies.first_presented_fvg   -> results/first_presented_fvg/
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import to_ny, trading_day
from backtester.studies.daily_fvg_first_touch import build_daily

OUT = Path("results/first_presented_fvg")
SIZES, TFS, RACES = (0.5, 1.0, 1.5, 2.0), (5, 15, 60, 240), (0.1, 0.25, 0.5)
TAP_DAYS, AFTER_DAYS, N_CTRL = 20, 5, 40
SESS = [("Asia 8PM-12AM", 1200, 1440), ("London 2-5AM", 120, 300), ("Premarket 8-9:30", 480, 570),
        ("NY AM 9:30-12", 570, 720), ("Lunch 12-1:30", 720, 810), ("PM 1:30-4", 810, 960)]


def session(m):
    return next((n for n, a, b in SESS if a <= m < b), "Other hours")


class Market:
    def __init__(self, sym):
        self.sym = sym
        raw = load_bars(f"data/raw/{sym}.v.0_ohlcv-1m")
        adj, off = back_adjust(raw)
        self.O, self.H, self.L, self.C = (adj[c].to_numpy() for c in ("open", "high", "low", "close"))
        self.off = off.to_numpy()
        self.ny = to_ny(adj.index)
        self.mod = np.asarray(self.ny.hour * 60 + self.ny.minute)
        td = np.asarray(trading_day(adj.index))
        self.dayno = np.r_[0, np.cumsum(td[1:] != td[:-1])]
        self.day_start = np.r_[np.flatnonzero(np.r_[True, td[1:] != td[:-1]]), len(td)]
        daily = build_daily(adj)
        rng = (daily.high - daily.low)[daily.n_bars > 600].rolling(14).mean()
        rng = rng.reindex(daily.index).ffill().shift(1)
        self.A = pd.Series(td).map(rng).to_numpy()
        self.n = len(td)
        self.tf = {}
        for tf in TFS:
            key = self.dayno.astype(np.int64) * 10000 + ((self.mod - 1080) % 1440) // tf
            s = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
            e = np.r_[s[1:], self.n] - 1
            hi, lo = np.maximum.reduceat(self.H, s), np.minimum.reduceat(self.L, s)
            end_c = np.full(self.n, np.nan)
            end_c[e] = self.C[e]                      # candle close, placed on the candle's last minute
            self.tf[tf] = (s, e, hi, lo, end_c, np.searchsorted(s, np.arange(self.n), "right") - 1)

    def day_limit(self, i, days):
        return self.day_start[min(self.dayno[i] + days + 1, len(self.day_start) - 1)]

    def legs(self, X):
        """(direction, start idx, start price, idx where it became long, idx where the opposite leg became long)."""
        H, L, A = self.H.tolist(), self.L.tolist(), self.A.tolist()
        i0 = int(np.flatnonzero(np.isfinite(self.A))[0])
        st, hi, lo, ih, il, out = 0, H[i0], L[i0], i0, i0, []
        for i in range(i0 + 1, self.n):
            h, l, x = H[i], L[i], A[i] * X
            if st >= 0 and h > hi:
                hi, ih = h, i
            elif st >= 0 and hi - l >= x:
                out.append([-1, ih, hi, i, self.n])
                if len(out) > 1:
                    out[-2][4] = i
                st, lo, il = -1, l, i
                continue
            if st <= 0 and l < lo:
                lo, il = l, i
            elif st <= 0 and h - lo >= x:
                out.append([1, il, lo, i, self.n])
                if len(out) > 1:
                    out[-2][4] = i
                st, hi, ih = 1, h, i
        return out[1:]                                  # the first one has an unknown start

    def gaps(self, tf, leg):
        """All gaps in the leg's direction, in order: (bottom, top, idx of last minute of candle 3)."""
        d, i0, _, _, iend = leg
        s, e, hi, lo, _, pos = self.tf[tf]
        k = np.arange(pos[i0] + 2, pos[min(iend, self.n - 1)] + 1)
        k = k[e[k] < iend]
        if not k.size:
            return []
        k = k[lo[k] > hi[k - 2]] if d == 1 else k[hi[k] < lo[k - 2]]
        return [(hi[q - 2], lo[q], e[q]) if d == 1 else (hi[q], lo[q - 2], e[q]) for q in k]

    def measure(self, tf, leg, bot, top, f):
        """Follow one zone from its third candle's close (f)."""
        d, i0, p0, ic, _ = leg
        H, L, O, A = self.H, self.L, self.O, self.A[ic]
        near, far = (top, bot) if d == 1 else (bot, top)
        end_c = self.tf[tf][4]
        r = {"fresh": True, "dead": False, "tapped": False}
        if f < ic:                                      # between the gap finishing and the leg becoming long
            a, b = f + 1, ic + 1
            r["fresh"] = not ((L[a:b] <= near).any() if d == 1 else (H[a:b] >= near).any())
            r["dead"] = bool((d * (end_c[a:b] - far) < 0).any())
        go = max(f, ic) + 1
        if r["dead"] or go >= self.n:
            return r
        lim = self.day_limit(go, TAP_DAYS)
        r["full_window"] = lim < self.n
        w = np.flatnonzero(L[go:lim] <= near) if d == 1 else np.flatnonzero(H[go:lim] >= near)
        if not w.size:
            return r
        t = go + int(w[0])
        E = min(near, O[t]) if d == 1 else max(near, O[t])
        stop = self.day_limit(t, AFTER_DAYS)
        fav = d * ((H if d == 1 else L)[t:stop] - E)
        adv = -d * ((L if d == 1 else H)[t:stop] - E)
        fav[0] = 0.0                                    # order inside the tap minute is unknown
        ext = H[i0:t].max() if d == 1 else L[i0:t].min()
        r.update(tapped=True, tap_i=t, entry=E, days_to_tap=int(self.dayno[t] - self.dayno[go]),
                 leg_adr=d * (ext - p0) / A, pullback_pct=100 * d * (ext - E) / (d * (ext - p0)),
                 jumped_past=bool(d * (O[t] - far) < 0))

        def first(x):
            z = np.flatnonzero(x)
            return int(z[0]) if z.size else 10 ** 9

        for q in RACES:
            g, b = first(fav >= q * A), first(adv >= q * A)
            r[f"race_{q}"] = np.nan if g == b == 10 ** 9 else float(g < b)
            if q == 0.25:
                r["drawdown_before_0.25_pts"] = adv[:g].max() if g < b else np.nan
        g, b = first(fav >= d * (ext - E) + 0.25), first(adv >= d * (E - p0) + 0.25)
        r["new_extreme"] = np.nan if g == b == 10 ** 9 else float(g < b)
        r["coin_new_extreme"] = d * (E - p0) / (d * (ext - p0))
        thr = first(d * (end_c[t:stop] - far) < 0)
        r["ran_through"] = thr < 10 ** 9
        r["min_to_run_through"] = thr if thr < 10 ** 9 else np.nan
        m = min(thr + 1, len(fav))
        pk = int(fav[:m].argmax())
        r["bounce_pts"], r["drawdown_pts"] = fav[pk], max(adv[:pk + 1].max(), 0)
        r["bounce_adr"] = fav[pk] / A
        for q in RACES:                                 # got this bounce before a close through the gap
            r[f"bounce_{q}_first"] = bool(first(fav >= q * A) <= thr)
        return r


def study(sym, M=None, sets=None, tfs=TFS, main_size=1.0):
    """sets: list of (label, legs); default = the average-day zigzag at every size in SIZES."""
    M = M or Market(sym)
    rows, ctrl = [], []
    rng = np.random.default_rng(7)
    for X, legs in (sets or [(x, M.legs(x)) for x in SIZES]):
        print(sym, X, len(legs), flush=True)
        for tf in tfs:
            firsts = {}
            for li, leg in enumerate(legs):
                d, i0, p0, ic, iend = leg
                big_seen = False
                for num, (bot, top, f) in enumerate(M.gaps(tf, leg), 1):
                    big = (top - bot) >= 0.05 * M.A[ic]
                    first_big = big and not big_seen
                    big_seen |= big
                    if num == 1:
                        firsts[li] = (bot, top)
                    if main_size != "all" and X != main_size and not (num == 1 or first_big):
                        continue                        # later gaps are only needed for the main swing size
                    r = M.measure(tf, leg, bot, top, f)
                    o = M.off[f]
                    rows.append({"market": sym, "swing_size_adr": X, "gap_tf_min": tf, "leg": li,
                                 "direction": "up" if d == 1 else "down", "gap_number": num, "first_big_gap": first_big,
                                 "swing_start": M.ny[i0], "swing_start_price": p0 - M.off[i0], "became_long": M.ny[ic],
                                 "gap_formed": M.ny[f], "gap_bottom": bot - o, "gap_top": top - o,
                                 "gap_pts": top - bot, "adr_pts": M.A[ic], "gap_session": session(M.mod[f]),
                                 "formed_before_long": f < ic, **r})
                    if r["tapped"]:
                        t = r["tap_i"]
                        rows[-1].update(tap_time=M.ny[t], tap_session=session(M.mod[t]), entry=r["entry"] - M.off[t])
            # plain price zones at the same depth in other legs
            base = [x for x in rows if x["swing_size_adr"] == X and x["gap_tf_min"] == tf and x["gap_number"] == 1
                    and x["tapped"] and x["fresh"] and x["formed_before_long"]]
            s, e, hi, lo, _, pos = M.tf[tf]
            for ev, x in enumerate(base):
                d0, _, q0, c0, _ = legs[x["leg"]]
                b0, t0 = firsts[x["leg"]]
                near = t0 if d0 == 1 else b0
                depth, wid = d0 * (near - q0) / M.A[c0], (t0 - b0) / M.A[c0]
                for li in rng.choice(len(legs), N_CTRL):
                    leg = legs[li]
                    d, i0, p0, ic, _ = leg
                    if li == x["leg"]:
                        continue
                    nr = p0 + d * depth * M.A[ic]
                    fr = nr - d * wid * M.A[ic]
                    bot, top = min(nr, fr), max(nr, fr)
                    if li in firsts and bot <= firsts[li][1] and top >= firsts[li][0]:
                        continue
                    k = np.arange(pos[i0] + 1, pos[ic] + 1)
                    k = k[e[k] < ic]
                    k = k[lo[k] > top] if d == 1 else k[hi[k] < bot]
                    if not k.size:
                        continue
                    r = M.measure(tf, leg, bot, top, e[k[0]])
                    if r["fresh"] and not r["dead"]:
                        if r["tapped"]:
                            r["tap_session"] = session(M.mod[r["tap_i"]])
                        ctrl.append({"market": sym, "swing_size_adr": X, "gap_tf_min": tf, "event": ev, "leg": li, **r})
    return pd.DataFrame(rows), pd.DataFrame(ctrl)


def pct(x):
    x = pd.Series(x).dropna().astype(float)
    return round(100 * x.mean(), 1) if len(x) else np.nan


def line(g):
    """One summary row. g = live (not dead) zones."""
    t = g[g.tapped]
    r = t["race_0.25"].dropna().astype(float)
    ci = 196 * np.sqrt(0.25 / len(r)) if len(r) else np.nan
    return {"gaps": len(g), "came_back_%": pct(g.tapped), "came_back_5d_%": pct(g.tapped & (g.days_to_tap <= 5)),
            "taps": len(t), "bounce_wins_race_0.1": pct(t["race_0.1"]), "bounce_wins_race_0.25": pct(r),
            "luck_band_+-": round(ci, 1), "bounce_wins_race_0.5": pct(t["race_0.5"]),
            "bounce_0.1_before_run_through_%": pct(t["bounce_0.1_first"]),
            "bounce_0.25_before_run_through_%": pct(t["bounce_0.25_first"]),
            "bounce_0.5_before_run_through_%": pct(t["bounce_0.5_first"]),
            "ran_through_in_5d_%": pct(t.ran_through), "median_bounce_pts": round(t.bounce_pts.median(), 1),
            "median_bounce_%_of_day": round(100 * t.bounce_adr.median(), 1),
            "median_drawdown_pts": round(t.drawdown_pts.median(), 1),
            "median_pullback_%_of_swing": round(t.pullback_pct.median(), 1),
            "new_extreme_%": pct(t.new_extreme), "new_extreme_by_luck_%": pct(t.coin_new_extreme[t.new_extreme.notna()])}


def table(df, by):
    return pd.DataFrame([{**dict(zip(by, k if isinstance(k, tuple) else (k,))), **line(g)}
                         for k, g in df.groupby(by, sort=False)])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = [study(s) for s in ("NQ", "ES")]
    ev, ct = (pd.concat([r[i] for r in res], ignore_index=True) for i in (0, 1))
    ev.to_parquet(OUT / "all_gaps.parquet")
    ct.to_parquet(OUT / "plain_price_zones.parquet")
    summarize(ev, ct)


def summarize(ev, ct):
    for c in ("tapped", "ran_through", "fresh", "dead"):
        ev[c] = ev[c].fillna(False).astype(bool)
        ct[c] = ct[c].fillna(False).astype(bool)
    key = ["market", "swing_size_adr", "gap_tf_min"]
    f1 = ev[ev.gap_number == 1]
    life = f1.groupby(key).agg(swings_with_gap=("leg", "size"), dead_before_long=("dead", "mean"),
                               tapped_before_long=("fresh", lambda x: 1 - x.mean()),
                               median_gap_pts=("gap_pts", "median")).round(3).reset_index()
    ok = f1[~f1.dead]
    T = {"before_swing_is_long": life, "first_gap_fresh": table(ok[ok.fresh], key),
         "first_gap_fresh_or_tapped_before": table(ok, key),
         "first_big_gap": table(ev[ev.first_big_gap & ~ev.dead & ev.fresh], key),
         "plain_price": table(ct, key)}
    m = ev[(ev.swing_size_adr == 1) & ~ev.dead & ev.fresh].copy()
    m["which_gap"] = m.gap_number.map(lambda n: {1: "1st", 2: "2nd", 3: "3rd"}.get(n, "4th or later"))
    T["first_vs_later_gaps"] = table(m.sort_values("gap_number"), ["market", "gap_tf_min", "which_gap"])
    m1 = m[m.gap_number == 1].copy()
    order = [s[0] for s in SESS] + ["Other hours"]
    for c in ("tap_session", "gap_session"):
        z = m1.dropna(subset=[c]).assign(o=lambda q: q[c].map(order.index)).sort_values(["market", "gap_tf_min", "o"])
        T[f"by_{c}"] = table(z, ["market", "gap_tf_min", c])
    m1["year"] = m1.gap_formed.map(lambda x: x.year)
    T["by_year"] = table(m1, ["market", "gap_tf_min", "year"])
    T["by_direction"] = table(m1, ["market", "gap_tf_min", "direction"])
    tp = m1[m1.tapped].copy()
    tp["swing_grew_to"] = pd.cut(tp.leg_adr, [0, 1.5, 2, 3, 99], labels=["1-1.5 days", "1.5-2", "2-3", "3+"]).astype(str)
    T["by_swing_length_at_tap"] = table(tp.sort_values("leg_adr"), ["market", "gap_tf_min", "swing_grew_to"])
    both = m1[m1.tapped].assign(market="NQ+ES")
    z = both.assign(o=lambda q: q.tap_session.map(order.index)).sort_values(["gap_tf_min", "o"])
    T["by_tap_session_nq_es_together"] = table(z, ["gap_tf_min", "tap_session"]).drop(
        columns=["median_bounce_pts", "median_drawdown_pts"])      # NQ and ES points do not mix
    T["extra_timing"] = pd.DataFrame([
        {"market": k[0], "gap_tf_min": k[1], "taps": len(g), "median_days_to_come_back": g.days_to_tap.median(),
         "median_min_to_run_through": g.min_to_run_through.median(),
         "ran_through_within_1h_%": pct(g.min_to_run_through <= 60),
         "winners_median_drawdown_pts": g["drawdown_before_0.25_pts"].median(),
         "median_quarter_day_pts": (0.25 * g.adr_pts).median(), "median_gap_pts": g.gap_pts.median()}
        for k, g in m1[m1.tapped].groupby(["market", "gap_tf_min"])])
    for n, t in T.items():
        t.to_csv(OUT / f"{n}.csv", index=False)
    return T


if __name__ == "__main__":
    import sys
    if "--tables" in sys.argv:                          # rebuild the tables from the saved rows
        summarize(pd.read_parquet(OUT / "all_gaps.parquet"), pd.read_parquet(OUT / "plain_price_zones.parquet"))
    else:
        main()
