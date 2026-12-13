"""Daily gap plan with 15-, 30- and 45-second inversion entries instead of the 1-minute inversion.

Everything else is the current plan (told for a buy; sells are mirrored): overnight first tap of a daily gap on NQ or
ES, stop at the gap's far edge (followers: the matched stop), part off at 0.5R, stop to breakeven, runner 2R, flat by
4 PM ET, followers on the other index. Costs: entry and stops 1 tick worse, targets need 1 tick through, $1.24 per
micro round turn (placeholder).

Entry: after the tap, the first 15s / 30s / 45s candle that closes above an opposing gap of the same size candles (formed up to 1 hour before
the tap, not already closed through before the tap). Buy the next traded second, +1 tick. The inverting candle must be a
later candle than the one that tapped.
Setups: ALL 280 overnight taps, so nothing is picked with hindsight. Leaders must be tradeable at 4 micros / $3,500, and
a follower trades only if it has no trade of its own in the same direction within 24 hours (the plan's rules).
Entries and exits use 1-second prices where we have them; the rest of the day (only for taps that never became plan
trades) uses 1-minute candles, where the stop counts first if one candle holds both.
Size: "same micros" as the plan, or "same $ risk" as the 1-minute entry (more micros when the stop is closer, at most
150 on the 150k and 50 on the 50k).

Run:  python -m backtester.studies.daily_fvg_fast_inversion selftest   1-minute candles only -> must give the plan back
      python -m backtester.studies.daily_fvg_fast_inversion            needs data/raw/plan_1s and plan_1s_taps
-> results/.../flat_by_4pm/fast_inversion/
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_50k_flat_4pm as k50
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import fast_inversion_data as fd
from backtester.studies import plan_1s_data as p1
from backtester.studies.daily_fvg_first_touch import _md
from backtester.studies.daily_fvg_more_accounts import Book, report
from backtester.studies.daily_fvg_pullback_entry import CUT, TICK, ifvg_info, sim

OUT = fd.SETUPS.parent
PT = {"NQ": 2.0, "ES": 5.0}
C = mp.COMM_RT
NS = 1_000_000_000
# account, plan, MNQ, MES, part sold at 0.5R, max risk, max loss, daily limit, most micros
PLANS = [("150k", "4 + 4", 4, 4, 0.25, 3500, 7500, 4500, 150), ("50k", "4 + 3", 4, 3, 0.5, 1500, 2500, 1500, 50),
         ("50k", "safer 3 + 2", 3, 2, 0.25, 1000, 2500, 1500, 50)]


class Prices:
    """One market: 1-second prices inside the windows we own, 1-minute candles everywhere else (back-adjusted)."""

    def __init__(self, m, seconds=True):
        raw = load_bars(fd.PATHS[m])
        _, off = back_adjust(raw)
        off = pd.Series(np.asarray(off), index=raw.index)
        cols = ["open", "high", "low", "close", "instrument_id"]
        B, self.cover = raw[cols], []
        if seconds:
            parts = []
            for W, d in ((p1.windows(), p1.DATA), (fd.windows(), fd.DATA)):
                for w in W[W.market == m].itertuples():
                    b = pd.read_parquet(d / w.file, columns=cols).sort_index()
                    parts.append(b[(b.index >= w.start_utc) & (b.index < w.end_utc)])
                    self.cover.append((w.start_utc.value, w.end_utc.value))
            self.cover.sort()
            S = pd.concat(parts).sort_index()
            assert S.index.is_unique
            ns = B.index.as_unit("ns").asi8
            st, en = np.array(self.cover).T
            k = np.searchsorted(st, ns, side="right") - 1
            B = pd.concat([B[~((k >= 0) & (ns < en[k]))], S]).sort_index()
        o_ = off.reindex(B.index, method="ffill").to_numpy()
        o, h, l, c = (B[x].to_numpy() + o_ for x in cols[:4])
        self.ns, self.inst = B.index.as_unit("ns").asi8, B.instrument_id.to_numpy()
        self.fr = {1: (o, h, l, c), -1: (-o, -l, -h, -c)}

    def covered_until(self, t):
        for a, b in self.cover:
            if a <= t < b:
                while True:
                    nxt = [y for x, y in self.cover if x <= b < y]
                    if not nxt:
                        return b
                    b = max(nxt)
        return None


def inversion(P, sgn, tap_ns, start_ns, end_ns, tf):
    """(fill index, gap top, gap bottom) of the first tf-second inversion after the tap candle, or None."""
    a, b = np.searchsorted(P.ns, [start_ns, end_ns])
    key = P.ns[a:b] // (tf * NS)
    if len(key) < 4:
        return None
    s = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    e = np.r_[s[1:] - 1, len(key) - 1]
    _, h, l, c = P.fr[sgn]
    H, L, Cl = np.maximum.reduceat(h[a:b], s), np.minimum.reduceat(l[a:b], s), c[a:b][e]
    late = key[s] > tap_ns // (tf * NS)                    # candles after the one that tapped
    best = None
    for k in np.flatnonzero(H[2:] < L[:-2]) + 2:
        x = np.flatnonzero(Cl[k + 1:] > L[k - 2])
        if not len(x):
            continue
        j = int(x[0]) + k + 1
        if late[j] and (best is None or (j, -k) < best[:2]):
            best = (j, -k, L[k - 2], H[k])
    if best is None:
        return None
    j, _, top, bot = best
    f = a + int(e[j]) + 1
    # the last candle of the window may be cut short: it only counts when a later print exists inside the window
    return (f, top, bot) if f < b else None


def build(tf, seconds, PR, S, lookback=None):
    """One row per setup that gets an entry (before the plan's leader / follower / size rules)."""
    tap_s = {}
    for r in S[S.kind == "own"].itertuples():              # exact second of the tap, on the market that tapped
        P = PR[r.market]
        t = r.tap_utc.value
        a, b = np.searchsorted(P.ns, [t, t + 60 * NS])
        hit = np.flatnonzero(P.fr[r.sgn][2][a:b] <= r.near)
        assert len(hit), (r.market, r.fvg_id, "no tap in the tap minute")
        tap_s[r.market, r.fvg_id] = P.ns[a + hit[0]]
    rows, late = [], 0
    for r in S.itertuples():
        P = PR[r.market]
        lead = r.market if r.kind == "own" else {"NQ": "ES", "ES": "NQ"}[r.market]
        tap = int(tap_s[lead, r.fvg_id])
        ny = r.tap_utc.tz_convert("America/New_York")
        day = (ny.tz_localize(None) + pd.Timedelta(hours=6)).normalize()
        four = (day + pd.Timedelta(hours=16)).tz_localize("America/New_York").value
        lb = lookback or (120 if ny.hour == 18 and ny.weekday() != 6 else 60)
        end = four
        if seconds:
            end = min(four, P.covered_until(r.tap_utc.value))
        inv = inversion(P, int(r.sgn), tap, r.tap_utc.value - lb * 60 * NS, end, tf)
        if inv is None:
            late += 1
            continue
        f, top, bot = inv
        bars = P.fr[int(r.sgn)]
        E = bars[0][f] + TICK
        R = E - r.far if r.kind == "own" else r.leader_gap_atr * r.atr
        if not R > 0:
            continue
        cap = int(np.searchsorted(P.ns, four))
        g1, g2, j1, j2, dd = sim(bars, f, cap, E, E - R, E + 0.5 * R, E + 2 * R)
        nyt = lambda j: pd.Timestamp(P.ns[j], tz="UTC").tz_convert("America/New_York").tz_localize(None)
        m_end = np.searchsorted(P.ns, (P.ns[f] // (60 * NS) + 1) * 60 * NS)
        rows.append({"market": r.market, "kind": r.kind, "fvg_id": r.fvg_id, "direction": r.direction, "sgn": int(r.sgn),
                     "pt": PT[r.market], "tap_utc": r.tap_utc, "touch_session": r.touch_session, "entry": E, "stop_pts": R,
                     "entry_exact": nyt(f), "entry_time": nyt(f).floor("min"), "exit1_time": nyt(j1).floor("min"),
                     "exit_time": nyt(max(j1, j2)).floor("min"), "leg1_pts": g1, "leg2_pts": g2, "open_dd_pts": dd,
                     "first_low": bars[2][f:m_end].min(), "secs_after_tap": (P.ns[f] - tap) / NS,
                     "ifvg_size": top - bot, "roll1": int(P.inst[j1] != P.inst[f]), "roll2": int(P.inst[j2] != P.inst[f])})
    X = pd.DataFrame(rows)
    X["r1"] = X.stop_pts * X.pt + C
    return X, late


def pick(X):
    """The plan's rules: leaders tradeable at 4 micros / $3,500; followers only without an own trade that way in 24h."""
    own = X[(X.kind == "own") & (4 * X.r1 <= 3500)]
    keep = []
    for r in X[X.kind == "follower"].itertuples():
        lead = "ES" if r.market == "NQ" else "NQ"
        if not ((own.market == lead) & (own.fvg_id == r.fvg_id)).any():
            continue
        o = own[(own.market == r.market) & (own.direction == r.direction)]
        if not ((o.tap_utc - r.tap_utc).abs() <= pd.Timedelta(hours=24)).any():
            keep.append(r.Index)
    return pd.concat([own, X.loc[keep]]).reset_index(drop=True)


def load_setups():
    S = pd.read_csv(fd.SETUPS)
    S["tap_utc"] = pd.to_datetime(S.tap_utc, utc=True)
    S["near"] = S.far + S.size_pts                         # long frame: the gap's top is the edge price taps first
    S["leader_gap_atr"] = S.leader_gap_atr.astype(float)
    return S


def selftest():
    S = load_setups()
    PR = {m: Prices(m, seconds=False) for m in fd.PATHS}
    X, late = build(60, False, PR, S, lookback=240)
    T = pick(X)
    A = k50.load()
    I = ifvg_info()[["market", "kind", "fvg_id", "entry"]]
    A = A.merge(I, on=["market", "kind", "fvg_id"])
    A = A[4 * (A.stop_pts * A.pt + C) <= 3500]
    T = T[4 * T.r1 <= 3500]
    M = T.merge(A, on=["market", "kind", "fvg_id"], how="outer", suffixes=("", "_plan"), indicator=True)
    print("no entry:", late, "| trades here / plan:", len(T), len(A), "|", M._merge.value_counts().to_dict())
    print(M[M._merge != "both"][["market", "kind", "fvg_id", "entry_time", "entry_time_plan", "stop_pts", "stop_pts_plan"]].to_string())
    B = M[M._merge == "both"]
    for c in ("entry", "stop_pts", "leg1_pts", "leg2_pts", "open_dd_pts"):
        print(f"  {c}: biggest difference {(B[c] - B[c + '_plan']).abs().max():.6f}")
    print("  entry time differs:", int((B.entry_time != B.entry_time_plan).sum()))
    return T


def sizes(T, base, n_nq, n_es, cap, mx, same_risk):
    n = np.where(T.market == "NQ", n_nq, n_es)
    if same_risk:
        b = T.merge(base[["market", "kind", "fvg_id", "r1"]], on=["market", "kind", "fvg_id"], how="left",
                    suffixes=("", "_1m")).r1_1m.to_numpy()
        want = np.where(np.isfinite(b), n * b, n * T.r1)
        return np.where(want <= cap, np.minimum(np.floor(want / T.r1 + 1e-9), mx), 0).astype(int)
    return np.where(n * T.r1 <= cap, n, 0).astype(int)


def table(variants, base):
    rows = []
    for name, (T, late) in variants.items():
        B = Book(T)
        T = B.A
        hit = T.leg1_pts > 0
        info = {"entry": name, "no_entry": late, "trades": len(T), "median_min_after_tap": round(T.secs_after_tap.median() / 60, 1),
                "median_stop_NQ": round(T[T.market == "NQ"].stop_pts.median(), 1),
                "median_stop_ES": round(T[T.market == "ES"].stop_pts.median(), 1),
                "hit_half_R_pct": round(100 * hit.mean(), 1), "hit_2R_pct": round(100 * (T.leg2_pts >= 2 * T.stop_pts - 1e-6).mean(), 1)}
        for acct, plan, a, b, fr, cap, ml, dl, mx in PLANS:
            for sr in ((False,) if name.startswith("1m") else (False, True)):
                n = sizes(T, base, a, b, cap, mx, sr)
                k1 = np.floor(fr * n + 0.5).astype(int)
                pnl, on = k1 * B.net1 + (n - k1) * B.net2, n > 0
                R = (pnl / np.where(on, n * B.r1, 1))
                e = (T.entry_time < CUT).to_numpy()
                r = report(B, n, k1, ml, dl)
                rows.append({"account": acct, "plan": plan, **info, "size": "same $ risk" if sr else "same micros",
                             "traded": int(on.sum()), "green_pct": r["full_green_pct"], "avg_R": round(R[on].mean(), 3),
                             "avg_R_2022_24": round(R[on & e].mean(), 3), "avg_R_2025_26": round(R[on & ~e].mean(), 3),
                             "green_2022_24": r["pick_green_pct"], "green_2025_26": r["check_green_pct"],
                             "usd_month": r["full_usd_per_month"], "usd_month_2022_24": r["pick_usd_per_month"],
                             "usd_month_2025_26": r["check_usd_per_month"], "worst_dip": r["full_worst_dip_usd"], "max_loss": ml,
                             "breaks": r["full_breaks"], "daily_limit_days": r["full_daily_limit_days"],
                             "losing_streak": r["losing_streak"], "worst_month": r["worst_month_usd"],
                             "median_micros": int(np.median(n[on]))})
    return pd.DataFrame(rows)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    S = load_setups()
    PR = {m: Prices(m) for m in fd.PATHS}
    V = {}
    for name, tf in (("1m inversion (plan)", 60), ("45s inversion", 45), ("30s inversion", 30), ("15s inversion", 15)):
        X, late = build(tf, True, PR, S)
        T = pick(X)
        T.to_csv(OUT / f"trades_{tf}s.csv", index=False)
        V[name] = (T, late)
    base = V["1m inversion (plan)"][0]
    G = table(V, base)
    G.to_csv(OUT / "summary.csv", index=False)
    # the same setups next to each other
    key, H = ["market", "kind", "fvg_id"], []
    for name in list(V)[1:]:
        M = V[name][0].merge(base, on=key, suffixes=("", "_1m"))
        R = lambda s: ((0.25 * M["leg1_pts" + s] + 0.75 * M["leg2_pts" + s]) * M.pt - C) / M["r1" + s]
        for lab, q in (("all", M.index == M.index), ("2022-24", M.entry_time < CUT), ("2025-26", M.entry_time >= CUT)):
            H.append({"entry": name, "period": lab, "same_setups": int(q.sum()),
                      "median_min_earlier": round(((M.entry_exact_1m - M.entry_exact).dt.total_seconds() / 60)[q].median(), 1),
                      "median_better_price_R": round(((M.entry_1m - M.entry) / M.stop_pts_1m)[q].median(), 3),
                      "green_fast": round(100 * (R("")[q] > 0).mean(), 1), "green_1m": round(100 * (R("_1m")[q] > 0).mean(), 1),
                      "avg_R_fast": round(R("")[q].mean(), 3), "avg_R_1m": round(R("_1m")[q].mean(), 3)})
    H = pd.DataFrame(H)
    H.to_csv(OUT / "same_setups_side_by_side.csv", index=False)
    with open(OUT / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# 15s and 30s inversion entries\n\n```\n" + __doc__ + "```\n\n" + _md(G) + "\n\n## Same setups side by side\n\n"
                 + _md(H) + "\n")
    return G, H


if __name__ == "__main__":
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 60)
    if "selftest" in sys.argv:
        selftest()
    else:
        for t in run():
            print(t.to_string(index=False), "\n")
