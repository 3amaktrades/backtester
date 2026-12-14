"""Quick-target trade off the first presented FVG of a long swing (NQ, ES; same 386 taps as the main study).

- Entry: limit at the gap's near edge, live from the first tap. Price must trade 1 tick through it to fill (if a minute
  opens past it, fill at that open). Cancelled if price runs the target distance away first, or at the day's end.
- Targets: 15 / 25 / 30 / 35 / 50 NQ points, 5% / 10% of a day's range, 1R, 2R, and the next opposing 15m FVG.
- Stops: gap's far edge + 0 / 5 / 10 / 20 NQ points, fixed 15 / 25 / 35 / 50 / 75 NQ points, 10% of a day's range.
  ES uses NQ points / 4.
- Target needs 1 tick through; stop slips 1 tick (or fills at the open if price jumps it); stop and target in one
  minute = stop; on the fill minute the target counts only if that minute closes past it. Out at the last minute before 5 PM NY that day, 1 tick slip.
- Costs: $0.62 per side per micro (MNQ $2/pt, MES $5/pt). R = result after costs / planned stop distance.
Picked on 2021-24, checked on 2025-26.

Run: python -m backtester.studies.first_presented_fvg_trade -> results/first_presented_fvg/quick_target_trade/
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from backtester.studies.first_presented_fvg import OUT, Market, session

DIR = OUT / "quick_target_trade"
PT, TICK, COMM = {"NQ": 2.0, "ES": 5.0}, 0.25, 0.62
TARGETS = ["15", "25", "30", "35", "50", "5%day", "10%day", "1R", "2R", "nextFVG"]
STOPS = ["edge+0", "edge+5", "edge+10", "edge+20", "15", "25", "35", "50", "75", "10%day"]


def run(sym):
    M = Market(sym)
    div = 1.0 if sym == "NQ" else 4.0
    nxt = pd.read_csv(OUT / "first_reaction" / "all_taps.csv")
    nxt = nxt[nxt.market == sym].set_index("leg").next_fvg_dist_pts
    rows = []
    for li, leg in enumerate(M.legs(1.0)):
        g = M.gaps(15, leg)
        if not g:
            continue
        bot, top, f = g[0]
        r = M.measure(15, leg, bot, top, f)
        if r["dead"] or not r["fresh"] or not r["tapped"]:
            continue
        d, A, t = leg[0], M.A[leg[3]], r["tap_i"]
        near, far = (top, bot) if d == 1 else (bot, top)
        end = M.day_start[M.dayno[t] + 1]
        O, C = M.O[t:end], M.C[t:end]
        good, bad = (M.H[t:end], M.L[t:end]) if d == 1 else (M.L[t:end], M.H[t:end])
        thru = np.flatnonzero(d * (near - bad) >= TICK)
        for sn in STOPS:
            for tn in TARGETS:
                base = {"market": sym, "leg": li, "tap_time": M.ny[t], "tap_session": session(M.mod[t]),
                        "direction": "long" if d == 1 else "short", "stop": sn, "target": tn}

                def dist(E):
                    s = (d * (E - far) + float(sn[5:]) / div if sn.startswith("edge") else
                         0.1 * A if sn == "10%day" else float(sn) / div)
                    s = np.ceil(s / TICK - 1e-9) * TICK
                    g = (s * float(tn[0]) if tn.endswith("R") else float(tn[:-4]) / 100 * A if tn.endswith("day")
                         else nxt.get(li, np.nan) if tn == "nextFVG" else float(tn) / div)
                    return s, g if np.isnan(g) else np.ceil(g / TICK - 1e-9) * TICK

                if not thru.size:
                    rows.append({**base, "status": "missed"})
                    continue
                k = int(thru[0])
                E = near if d * (O[k] - near) >= 0 else O[k]
                risk, tgt = dist(E)
                if np.isnan(tgt):
                    continue
                if risk < TICK * 2 or tgt <= 0:
                    rows.append({**base, "status": "no_trade"})
                    continue
                if (d * (good[1:k] - near) >= tgt).any():
                    rows.append({**base, "status": "missed"})
                    continue
                S, T = E - d * risk, E + d * tgt
                hs = np.flatnonzero(d * (bad[k:] - S) <= 0)
                fav = good[k:].copy()
                fav[0] = C[k]                           # fill minute: only its close is surely after the fill
                ht = np.flatnonzero(d * (fav - T) >= TICK)
                js = k + hs[0] if hs.size else 10 ** 9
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
                dd = max(0.0, (-d * (upto - E)).max()) if upto.size else 0.0
                rows.append({**base, "status": "trade", "fill_time": M.ny[t + k], "entry": E - M.off[t],
                             "risk_pts": risk, "target_pts": tgt, "result": res, "pts": pts, "usd_per_micro": usd,
                             "gross_R": pts / risk, "R": usd / (risk * PT[sym]), "drawdown_pts": min(dd, risk),
                             "minutes": j - k})
    return pd.DataFrame(rows)


def stats(t):
    n = len(t)
    if not n:
        return {"trades": 0}
    t = t.sort_values("fill_time")
    w, l = t.usd_per_micro[t.usd_per_micro > 0].sum(), -t.usd_per_micro[t.usd_per_micro < 0].sum()
    eq = np.r_[0, t.R.cumsum()]
    return {"trades": n, "win_%": round(100 * (t.usd_per_micro > 0).mean(), 1), "avg_R": round(t.R.mean(), 3),
            "avg_R_+-": round(1.96 * t.R.std() / np.sqrt(n), 3), "avg_R_before_costs": round(t.gross_R.mean(), 3),
            "avg_usd_micro": round(t.usd_per_micro.mean(), 2), "total_usd_micro": round(t.usd_per_micro.sum()),
            "profit_factor": round(w / l, 2) if l else np.nan, "median_risk_pts": t.risk_pts.median(),
            "worst_drawdown_R": round((np.maximum.accumulate(eq) - eq).max(), 1)}


def grid(d):
    out = []
    for (s, t), g in d.groupby(["stop", "target"], sort=False):
        e = g[g.year < 2025]
        o = g[g.year >= 2025]
        out.append({"stop": s, "target": t, **stats(g), "avg_R_2021_24": round(e.R.mean(), 3), "n_2021_24": len(e),
                    "avg_R_2025_26": round(o.R.mean(), 3), "n_2025_26": len(o)})
    return pd.DataFrame(out)


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    a = pd.concat([run(s) for s in ("NQ", "ES")], ignore_index=True)
    a["year"] = a.tap_time.map(lambda x: x.year)
    a.to_parquet(DIR / "all_trades.parquet")
    print(a[(a.stop == "25") & (a.target == "30")].groupby("market").status.value_counts())
    t = a[a.status == "trade"]
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    for m, g in (("NQ", t[t.market == "NQ"]), ("ES", t[t.market == "ES"]), ("NQ_ES", t)):
        G = grid(g)
        G.to_csv(DIR / f"grid_{m}.csv", index=False)
        print("\n", m)
        print(G.pivot(index="stop", columns="target", values="avg_R").loc[STOPS, TARGETS])
        print(G.pivot(index="stop", columns="target", values="win_%").loc[STOPS, TARGETS])
        print(G.sort_values("avg_R_2021_24", ascending=False).head(6).to_string())
        print(G[G.target.isin(["25", "30", "35"])].to_string())
    s = pd.DataFrame([{"market": k[0], "stop": k[1], "target": k[2], "session": k[3], **stats(g)} for k, g in
                      t.groupby(["market", "stop", "target", "tap_session"])])
    s.to_csv(DIR / "by_session.csv", index=False)
    y = pd.DataFrame([{"market": k[0], "stop": k[1], "target": k[2], "year": k[3], **stats(g)} for k, g in
                      t.groupby(["market", "stop", "target", "year"])])
    y.to_csv(DIR / "by_year.csv", index=False)


if __name__ == "__main__":
    main()
