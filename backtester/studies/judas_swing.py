"""ICT Judas swing, every session, NQ and ES (standalone, no daily gaps).

Judas swing = early in a session price makes a false move through the PREVIOUS session's high or low (grabs the
stops there), then turns and goes the other way. Sessions (New York time) and the range they raid:
  Asia    18:00-24:00   raids the previous NY day session (9:30-16:00) high/low
  London  00:00-07:00   raids the Asia high/low
  NY AM   09:30-12:00   raids the London high/low (variant: the whole overnight 18:00-9:30 high/low)
  NY PM   13:30-16:00   raids the NY AM high/low
Rules:
- The session must open INSIDE that range. In the first 90 minutes, the first 1m candle that trades above the range
  high is a sweep of highs (-> look to SELL); below the range low -> look to BUY. A candle taking both = skipped.
- Reversal (entry at the next 1m open, 1 tick slippage):
    "close_back": a 1m candle closes back inside the range within 30 minutes of the sweep;
    "ifvg":       within 60 minutes, a 1m gap formed in the run into the sweep (from 30 min before) is closed
                  through the other way (the user's IFVG entry).
- Stop: the sweep's extreme (highest high from sweep to entry, for a sell) + buffer of 0 / 2% / 5% of a daily range,
  1 tick slippage.
- Exits: "1R", "2R", "other side" (the range's opposite high/low; skipped if not beyond the entry), and
  "0.5R + 2R" (half off at 0.5R, stop to breakeven, rest at 2R). Target needs 1 tick through; stop + target in the
  same 1m candle = stop; everything flat by 4 PM ET (Asia / London trades close at 4 PM that day if still open).
- One trade per session per day. R = points / risk points; $ per micro (MNQ $2/pt, MES $5/pt) after $0.62/side.
Picked on Dec 2021-2024 (best avg R, 100+ trades), checked on 2025-2026.

Run:  python -m backtester.studies.judas_swing  -> results/judas_swing/
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import to_ny, trading_day
from backtester.studies.daily_fvg_first_touch import _md, build_daily
from backtester.studies.daily_fvg_liq_targets import sim_runner
from backtester.studies.ny_am_sweep import simulate

MARKETS = {"NQ": ("data/raw/NQ.v.0_ohlcv-1m", 2.0), "ES": ("data/raw/ES.v.0_ohlcv-1m", 5.0)}
TICK, COMM = 0.25, 0.62
# name: (session start min, session end min, range start, range end) in minutes since 18:00 of the trading day
# (18:00 = 0, 24:00 = 360, 09:30 = 930, 16:00 = 1320). Asia's range is the previous day's 9:30-16:00.
SESS = {"asia": (0, 360, None, None), "london": (360, 780, 0, 360), "ny_am": (930, 1080, 360, 780),
        "ny_am_overnight": (930, 1080, 0, 930), "ny_pm": (1170, 1320, 930, 1080)}
WIN, BACK, IFVG_WIN = 90, 30, 60
BUFS = (0.0, 0.02, 0.05)
EXITS = ("1R", "2R", "other side", "0.5R + 2R")


def run_market(name, path, pt):
    raw = load_bars(path)
    adj, _ = back_adjust(raw)
    O, H, L, C = (adj[x].to_numpy() for x in ("open", "high", "low", "close"))
    ny = to_ny(adj.index)
    m = np.asarray(ny.hour * 60 + ny.minute)
    sm = (m - 18 * 60) % 1440          # minutes since 18:00
    td = np.asarray(trading_day(adj.index))
    daily = build_daily(adj)
    atr = (daily.high - daily.low).rolling(14).mean().shift(1)
    atr_d = dict(zip(daily.index.values, atr.to_numpy()))
    starts = np.flatnonzero(np.r_[True, td[1:] != td[:-1]])
    ends = np.r_[starts[1:], len(td)]
    rows, prev_rth = [], None
    for a, b in zip(starts, ends):
        s = sm[a:b]
        day = td[a]
        flat = np.flatnonzero(s < 1320)
        if not flat.size:
            continue
        last = a + flat[-1]               # 3:59 PM bar (last bar before 16:00)
        A = atr_d.get(day, np.nan)
        rth = np.flatnonzero((s >= 930) & (s < 1320))
        for sn, (s0, s1, r0, r1) in SESS.items():
            if sn == "asia":
                if prev_rth is None:
                    continue
                hi, lo = prev_rth
            else:
                ri = np.flatnonzero((s >= r0) & (s < r1))
                if ri.size < 30:
                    continue
                hi, lo = H[a + ri].max(), L[a + ri].min()
            si = np.flatnonzero((s >= s0) & (s < min(s0 + WIN, s1)))
            if si.size < 10 or not np.isfinite(A):
                continue
            k0 = a + si[0]
            if not (lo < O[k0] < hi):
                continue
            w = np.arange(k0, a + si[-1] + 1)
            up, dn = H[w] > hi, L[w] < lo
            ev = np.flatnonzero(up | dn)
            if not ev.size:
                continue
            k = w[ev[0]]
            if up[ev[0]] and dn[ev[0]]:
                continue
            d = -1 if up[ev[0]] else 1      # swept highs -> sell
            lvl = hi if d == -1 else lo
            other = lo if d == -1 else hi
            for et in ("close_back", "ifvg"):
                if et == "close_back":
                    cw = C[k:min(k + BACK, last) + 1]
                    hit = np.flatnonzero(cw < lvl) if d == -1 else np.flatnonzero(cw > lvl)
                    if not hit.size:
                        continue
                    ei = k + hit[0] + 1
                else:
                    lim, sig = min(k + IFVG_WIN, last), None
                    for q in range(max(k - 30, 2), lim + 1):
                        if d == -1 and L[q] > H[q - 2]:
                            hh = np.flatnonzero(C[max(q + 1, k):lim + 1] < H[q - 2])
                        elif d == 1 and H[q] < L[q - 2]:
                            hh = np.flatnonzero(C[max(q + 1, k):lim + 1] > L[q - 2])
                        else:
                            continue
                        if hh.size:
                            j = max(q + 1, k) + hh[0]
                            sig = j if sig is None else min(sig, j)
                    if sig is None:
                        continue
                    ei = sig + 1
                if ei > last:
                    continue
                E = O[ei] + d * TICK
                ext = H[k:ei].max() if d == -1 else L[k:ei].min()
                base = {"market": name, "session": sn, "entry_type": et, "day": pd.Timestamp(day),
                        "direction": "long" if d == 1 else "short", "sweep_time": ny[k].strftime("%H:%M"),
                        "entry_time": ny[ei].strftime("%H:%M")}
                for bf in BUFS:
                    stop = ext - d * bf * A
                    dist = d * (E - stop)
                    if dist <= TICK:
                        continue
                    for ex in EXITS:
                        if ex == "0.5R + 2R":
                            g1, g2, j1, j2, dd = sim_runner(H, L, O, C, d, ei, last + 1, E, dist, 2 * dist)
                            pnl = (g1 + g2) / 2
                            res = "target" if g2 >= 2 * dist - 1e-9 else ("partial" if g1 > 0 else "stop/time")
                        else:
                            tgt = E + d * dist * (1 if ex == "1R" else 2) if ex != "other side" else other
                            if d * (tgt - E) <= TICK:
                                continue
                            res, px, q, dd = simulate(d, E, stop, tgt, ei, last, H, L, O, C, TICK)
                            pnl = d * (px - E)
                        rows.append({**base, "stop": f"extreme+{int(bf * 100)}%range", "exit": ex,
                                     "risk_pts": dist, "result": res, "pnl_pts": pnl, "r": pnl / dist,
                                     "usd_per_micro": pnl * pt - 2 * COMM})
        if rth.size:
            prev_rth = (H[a + rth].max(), L[a + rth].min())
    return pd.DataFrame(rows)


def streak(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def run(out_dir=Path("results/judas_swing")):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    T = pd.concat([run_market(m, *v) for m, v in MARKETS.items()], ignore_index=True)
    T.to_parquet(out / "all_trades.parquet", index=False)
    T["p"] = np.where(T.day < "2025-01-01", "2021-24", "2025-26")
    M = (T.day.max() - T.day.min()).days / 30.44
    keys = ["market", "session", "entry_type", "stop", "exit"]
    rows = []
    for k, g in T.groupby(keys, sort=False):
        p1, p2 = g[g.p == "2021-24"], g[g.p == "2025-26"]
        yr = g.groupby(g.day.dt.year).r.sum()
        rows.append(dict(zip(keys, k)) | {
            "trades": len(g), "trades_per_month": round(len(g) / M, 1),
            "win_rate_pct": round(100 * (g.pnl_pts > 0).mean(), 1),
            "avg_r": round(g.r.mean(), 3), "avg_r_2021_24": round(p1.r.mean(), 3),
            "avg_r_2025_26": round(p2.r.mean(), 3),
            "win_rate_2021_24": round(100 * (p1.pnl_pts > 0).mean(), 1),
            "win_rate_2025_26": round(100 * (p2.pnl_pts > 0).mean(), 1),
            "median_risk_pts": round(g.risk_pts.median(), 2), "longest_losing_streak": streak((g.pnl_pts <= 0).tolist()),
            "usd_per_micro_per_month": round(g.usd_per_micro.sum() / M, 0),
            "years_positive": f"{int((yr > 0).sum())}/{len(yr)}"})
    G = pd.DataFrame(rows)
    G.to_csv(out / "grid_all.csv", index=False)
    P = (G[G.trades >= 100].sort_values("avg_r_2021_24", ascending=False)
         .groupby(["market", "session"]).head(1).sort_values(["market", "session"]))
    P.to_csv(out / "best_per_session_picked_on_2021_24.csv", index=False)
    HW = (G[(G.trades >= 100) & (G.avg_r_2021_24 > 0)].sort_values("win_rate_2021_24", ascending=False)
          .groupby(["market", "session"]).head(1).sort_values(["market", "session"]))
    HW.to_csv(out / "highest_win_rate_still_positive_2021_24.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Judas swing, every session\n\n```\n" + __doc__ + "```\n\n## Best per session (picked on 2021-24)\n\n"
                 + _md(P) + "\n\n## Highest win rate that still made money in 2021-24\n\n" + _md(HW) + "\n")
    return G, P, HW


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 30)
    G, P, HW = run()
    print(P.to_string(index=False))
    print(HW.to_string(index=False))
    print("combos positive in both periods:", ((G.avg_r_2021_24 > 0) & (G.avg_r_2025_26 > 0) & (G.trades >= 100)).groupby([G.market, G.session]).sum().to_string())
