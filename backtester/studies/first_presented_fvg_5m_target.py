"""Enter at the first presented 15m FVG of a long swing, target the next untouched opposing 5m FVG (NQ, ES).

Same 386 taps, entry, stops, fills and costs as first_presented_fvg_trade.py (limit at the gap's edge on the first tap,
out by 5 PM NY). Next 5m FVG = opposing 5m gap left on the way back to the first gap (between the swing's extreme and
the tap), finished before the tap minute and not touched since.
Targets:
  5m near        near edge of the nearest one
  5m far         far edge of the nearest one
  5m near 10%+   near edge of the nearest one that is at least 10% of a day's range away
  5m near 1R+    near edge of the nearest one that is at least as far as the stop
  15m near       near edge of the nearest opposing 15m gap (earlier test), for comparison
  25 pts, 30 pts quick fixed targets (ES: points / 4)
Every target is also run on "same" trades = trades that have all of 5m near and 15m near.
fair_% = win rate that pure luck would give for that stop and target distance: stop / (stop + target), before costs.

Run: python -m backtester.studies.first_presented_fvg_5m_target -> results/first_presented_fvg/5m_target_trade/
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtester.studies.first_presented_fvg import OUT, Market, session
from backtester.studies.first_presented_fvg_trade import COMM, PT, STOPS, TICK, stats

DIR = OUT / "5m_target_trade"
TARGETS = ["5m near", "5m far", "5m near 10%+", "5m near 1R+", "15m near", "25 pts", "30 pts"]


def opposing(M, tf, d, i0, t, E):
    """Untouched opposing gaps beyond E at minute t, nearest first: (near, far)."""
    s, e, hi, lo, _, pos = M.tf[tf]
    x = i0 + int(M.H[i0:t].argmax() if d == 1 else M.L[i0:t].argmin())
    q = np.arange(max(pos[x] + 1, 2), pos[t] + 1)
    q = q[e[q] < t]
    if not q.size:
        return []
    b, u = (hi[q], lo[q - 2]) if d == 1 else (hi[q - 2], lo[q])
    near, far = (b, u) if d == 1 else (u, b)
    a0 = e[q[0]] + 1
    seg = M.H[a0:t + 1] if d == 1 else M.L[a0:t + 1]   # best price after each candle, up to the tap minute
    after = (np.maximum.accumulate(seg[::-1])[::-1] if d == 1 else np.minimum.accumulate(seg[::-1])[::-1])
    j = e[q] + 1 - a0
    best = np.where(j < len(after), after[np.minimum(j, len(after) - 1)], np.nan)
    touched = (best >= near) if d == 1 else (best <= near)
    ok = (u > b) & (d * (near - E) > 0) & ~touched
    out = sorted(zip(near[ok], far[ok]), key=lambda z: d * z[0])
    return [(float(a), float(c)) for a, c in out]


def run(sym, M=None, legs=None):
    M = M or Market(sym)
    div = 1.0 if sym == "NQ" else 4.0
    rows, taps = [], []
    for li, leg in enumerate(M.legs(1.0) if legs is None else legs):
        g = M.gaps(15, leg)
        if not g:
            continue
        bot, top, f = g[0]
        r = M.measure(15, leg, bot, top, f)
        if r["dead"] or not r["fresh"] or not r["tapped"]:
            continue
        d, i0, A, t = leg[0], leg[1], M.A[leg[3]], r["tap_i"]
        near, edge = (top, bot) if d == 1 else (bot, top)
        end = M.day_start[M.dayno[t] + 1]
        O, C = M.O[t:end], M.C[t:end]
        good, bad = (M.H[t:end], M.L[t:end]) if d == 1 else (M.L[t:end], M.H[t:end])
        g5, g15 = opposing(M, 5, d, i0, t, r["entry"]), opposing(M, 15, d, i0, t, r["entry"])
        taps.append({"market": sym, "leg": li, "tap_time": M.ny[t], "direction": "long" if d == 1 else "short",
                     "entry_edge": near - M.off[t], "adr_pts": A, "n_5m": len(g5),
                     "near_5m": g5[0][0] - M.off[t] if g5 else np.nan, "far_5m": g5[0][1] - M.off[t] if g5 else np.nan,
                     "dist_5m_pts": d * (g5[0][0] - near) if g5 else np.nan,
                     "dist_15m_pts": d * (g15[0][0] - near) if g15 else np.nan})
        thru = np.flatnonzero(d * (near - bad) >= TICK)
        if not thru.size:
            continue
        k = int(thru[0])
        E = near if d * (O[k] - near) >= 0 else O[k]
        for sn in STOPS:
            risk = (d * (E - edge) + float(sn[5:]) / div if sn.startswith("edge") else
                    0.1 * A if sn == "10%day" else float(sn) / div)
            risk = np.ceil(risk / TICK - 1e-9) * TICK
            if risk < 2 * TICK:
                continue
            S = E - d * risk
            hs = np.flatnonzero(d * (bad[k:] - S) <= 0)
            js = k + hs[0] if hs.size else 10 ** 9
            lv = {"5m near": g5[0][0] if g5 else None, "5m far": g5[0][1] if g5 else None,
                  "5m near 10%+": next((z[0] for z in g5 if d * (z[0] - E) >= 0.1 * A), None),
                  "5m near 1R+": next((z[0] for z in g5 if d * (z[0] - E) >= risk), None),
                  "15m near": g15[0][0] if g15 else None,
                  "25 pts": E + d * 25 / div, "30 pts": E + d * 30 / div}
            for tn in TARGETS:
                T = lv[tn]
                if T is None or d * (T - E) < TICK:
                    continue
                if (d * (good[1:k] - T) >= 0).any():    # ran to the target before the order filled
                    continue
                fav = good[k:].copy()
                fav[0] = C[k]                           # fill minute: only its close is surely after the fill
                ht = np.flatnonzero(d * (fav - T) >= TICK)
                jt = k + ht[0] if ht.size else 10 ** 9
                if js == jt == 10 ** 9:
                    x, res, j = C[-1] - d * TICK, "day end", len(C) - 1
                elif js <= jt:
                    x = (min(S, O[js]) if d == 1 else max(S, O[js])) if js > k else S
                    x, res, j = x - d * TICK, "stop", js
                else:
                    x, res, j = T, "target", jt
                pts = d * (x - E)
                usd = pts * PT[sym] - 2 * COMM
                upto = bad[k:max(j, k + 1)] if res == "target" else bad[k:j + 1]
                rows.append({"market": sym, "leg": li, "tap_session": session(M.mod[t]), "year": M.ny[t].year,
                             "direction": "long" if d == 1 else "short", "stop": sn, "target": tn,
                             "fill_time": M.ny[t + k], "entry": E - M.off[t], "target_price": T - M.off[t],
                             "risk_pts": risk, "target_pts": d * (T - E), "target_R": d * (T - E) / risk, "result": res,
                             "pts": pts, "usd_per_micro": usd, "gross_R": pts / risk, "R": usd / (risk * PT[sym]),
                             "fair": risk / (risk + d * (T - E)), "minutes": j - k,
                             "drawdown_pts": min(risk, max(0.0, (-d * (upto - E)).max()))})
    return pd.DataFrame(rows), pd.DataFrame(taps)


def grid(t):
    out = []
    for (s, g), x in t.groupby(["stop", "target"], sort=False):
        a, b = x[x.year < 2025], x[x.year >= 2025]
        out.append({"stop": s, "target": g, **stats(x), "fair_%": round(100 * x.fair.mean(), 1),
                    "median_target_pts": x.target_pts.median(), "median_target_R": round(x.target_R.median(), 2),
                    "avg_R_2021_24": round(a.R.mean(), 3), "avg_R_2025_26": round(b.R.mean(), 3)})
    return pd.DataFrame(out)


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    res = [run(s) for s in PT]
    t, taps = (pd.concat([r[i] for r in res], ignore_index=True) for i in (0, 1))
    t.to_parquet(DIR / "all_trades.parquet")
    taps.to_csv(DIR / "all_taps.csv", index=False)
    print(taps.groupby("market").agg(taps=("leg", "size"), has5=("near_5m", "count"), d5=("dist_5m_pts", "median"),
                                     has15=("dist_15m_pts", "count"), d15=("dist_15m_pts", "median")))
    pd.set_option("display.width", 260, "display.max_columns", 30, "display.max_rows", 200)
    key = ["market", "leg", "stop"]
    both = t[t.target == "5m near"][key].merge(t[t.target == "15m near"][key])
    cols = ["stop", "target", "trades", "win_%", "fair_%", "avg_R", "avg_R_+-", "avg_usd_micro", "total_usd_micro",
            "worst_drawdown_R", "median_risk_pts", "median_target_pts", "avg_R_2021_24", "avg_R_2025_26"]
    for m, g in (("NQ", t[t.market == "NQ"]), ("ES", t[t.market == "ES"]), ("NQ_ES", t), ("same_trades", t.merge(both))):
        G = grid(g)
        G.to_csv(DIR / f"grid_{m}.csv", index=False)
        print("\n", m)
        print((G if m != "same_trades" else G[G.target.isin(["5m near", "15m near"])])[cols].to_string())
    for c in ("tap_session", "year", "direction"):
        pd.DataFrame([{"market": k[0], "stop": k[1], "target": k[2], c: k[3], **stats(g)} for k, g in
                      t.groupby(["market", "stop", "target", c])]).to_csv(DIR / f"by_{c}.csv", index=False)


if __name__ == "__main__":
    main()
