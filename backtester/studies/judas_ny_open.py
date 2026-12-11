"""Judas swing at the NY open (the user's version), NQ and ES, flat by 4 PM.

Liquidity at 9:30 ET (each still untaken at 9:29): overnight high/low (18:00-9:30), London high/low (00-07),
pre-market high/low (07-9:30), yesterday's NY session high/low (9:30-16:00). Highs = buy-side (BSL), lows = sell-side
(SSL).
Sweep: within the first N minutes after 9:30 (N = 3 -> 9:30-9:32, or N = 5 -> 9:30-9:34) a 1m candle trades
through one of them. Took a high -> look to SELL, took a low -> look to BUY. A candle that takes both sides = skipped.
Entries (next 1m open, 1 tick slippage):
  "next_candle":  right after the sweep candle closes, no confirmation;
  "close_back":   the first 1m close back on the other side of the swept level, within 15 minutes;
  "ifvg":         the first 1m gap of the run into the sweep (from 9:00) closed through the other way, within 60 min.
Stops (NQ points; ES uses a quarter):
  "extreme+X"  past the sweep's high (sell) / low (buy) up to the entry, X = 0, 5, 10, 20, 30, 50;
  "fixed X"    X = 20, 40, 60, 100, 150 points from entry;
  "range X"    X = 10%, 20%, 30% of a daily range (14-day average high-low) from entry.
Exits: "1R", "2R", "other side" (nearest untaken opposite level of the list above, beyond the entry), and
"0.5R + 2R" (half at 0.5R, stop to breakeven, half at 2R). Target needs 1 tick through; stop + target in one candle
= stop; flat at 3:59 PM. $ per micro after $0.62/side. Picked on Dec 2021-2024, checked on 2025-2026.

Run:  python -m backtester.studies.judas_ny_open  -> results/judas_ny_open/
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
from backtester.studies.judas_swing import streak
from backtester.studies.ny_am_sweep import simulate

MARKETS = {"NQ": ("data/raw/NQ.v.0_ohlcv-1m", 2.0), "ES": ("data/raw/ES.v.0_ohlcv-1m", 5.0)}
TICK, COMM = 0.25, 0.62
EXT = (0, 5, 10, 20, 30, 50)
FIX = (20, 40, 60, 100, 150)
RNG = (0.1, 0.2, 0.3)
EXITS = ("1R", "2R", "other side", "0.5R + 2R")


def run_market(name, path, pt):
    raw = load_bars(path)
    adj, _ = back_adjust(raw)
    O, H, L, C = (adj[x].to_numpy() for x in ("open", "high", "low", "close"))
    ny = to_ny(adj.index)
    sm = (np.asarray(ny.hour * 60 + ny.minute) - 18 * 60) % 1440   # minutes since 18:00
    td = np.asarray(trading_day(adj.index))
    daily = build_daily(adj)
    atr = dict(zip(daily.index.values, (daily.high - daily.low).rolling(14).mean().shift(1).to_numpy()))
    sc = 1.0 if name == "NQ" else 0.25
    starts = np.flatnonzero(np.r_[True, td[1:] != td[:-1]])
    ends = np.r_[starts[1:], len(td)]
    rows, prev = [], None
    for a, b in zip(starts, ends):
        s = sm[a:b]
        rth = np.flatnonzero((s >= 930) & (s < 1320))
        if rth.size < 60:
            prev = None
            continue
        k0, last = a + rth[0], a + rth[-1]
        A = atr.get(td[a], np.nan)
        pre = np.arange(a, k0)
        if pre.size < 60 or not np.isfinite(A):
            prev = (H[k0:last + 1].max(), L[k0:last + 1].min())
            continue
        lv_hi, lv_lo = [], []
        for nm, (r0, r1) in {"overnight": (0, 930), "london": (360, 780), "premarket": (780, 930)}.items():
            ri = a + np.flatnonzero((s >= r0) & (s < r1))
            if ri.size:
                lv_hi.append((nm, H[ri].max(), ri[-1]))
                lv_lo.append((nm, L[ri].min(), ri[-1]))
        if prev is not None:
            lv_hi.append(("prev_day", prev[0], a - 1))
            lv_lo.append(("prev_day", prev[1], a - 1))
        # untaken at 9:29
        hi_ok = [(n, v) for n, v, e in lv_hi if H[e + 1:k0].max(initial=-np.inf) < v]
        lo_ok = [(n, v) for n, v, e in lv_lo if L[e + 1:k0].min(initial=np.inf) > v]
        for win in (3, 5):
            sweep = None
            for k in range(k0, k0 + win):
                th = [(n, v) for n, v in hi_ok if H[k] > v]
                tl = [(n, v) for n, v in lo_ok if L[k] < v]
                if th and tl:
                    break
                if th or tl:
                    sweep = (k, -1, max(th, key=lambda x: x[1])) if th else (k, 1, min(tl, key=lambda x: x[1]))
                    break
            if sweep is None:
                continue
            k, d, (lname, lvl) = sweep
            for et in ("next_candle", "close_back", "ifvg"):
                if et == "next_candle":
                    ei = k + 1
                elif et == "close_back":
                    cw = C[k:min(k + 15, last) + 1]
                    hit = np.flatnonzero(cw < lvl) if d == -1 else np.flatnonzero(cw > lvl)
                    if not hit.size:
                        continue
                    ei = k + hit[0] + 1
                else:
                    lim, sig = min(k + 60, last), None
                    for q in range(k0 - 30, lim + 1):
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
                stops = {f"extreme+{x}": ext - d * x * sc for x in EXT}
                stops |= {f"fixed {x}": E - d * x * sc for x in FIX}
                stops |= {f"range {int(x * 100)}%": E - d * x * A for x in RNG}
                opp = [v for n, v in (lo_ok if d == -1 else hi_ok) if d * (v - E) > TICK]
                # opposite level must still be untaken up to the entry
                opp = [v for v in opp if (L[k0:ei].min() > v if d == -1 else H[k0:ei].max() < v)]
                other = (max(opp) if d == -1 else min(opp)) if opp else None
                base = {"market": name, "window_min": win, "entry_type": et, "day": pd.Timestamp(td[a]),
                        "direction": "long" if d == 1 else "short", "swept": lname,
                        "sweep_time": ny[k].strftime("%H:%M"), "entry_time": ny[ei].strftime("%H:%M")}
                for sn, stop in stops.items():
                    dist = d * (E - stop)
                    if dist <= TICK:
                        continue
                    for ex in EXITS:
                        if ex == "0.5R + 2R":
                            g1, g2, *_ = sim_runner(H, L, O, C, d, ei, last + 1, E, dist, 2 * dist)
                            pnl, res = (g1 + g2) / 2, ("target" if g2 >= 2 * dist - 1e-9 else "other")
                        else:
                            tgt = other if ex == "other side" else E + d * dist * (1 if ex == "1R" else 2)
                            if tgt is None:
                                continue
                            res, px, q, dd = simulate(d, E, stop, tgt, ei, last, H, L, O, C, TICK)
                            pnl = d * (px - E)
                        rows.append({**base, "stop": sn, "exit": ex, "risk_pts": dist, "result": res,
                                     "pnl_pts": pnl, "r": pnl / dist, "usd_per_micro": pnl * pt - 2 * COMM})
        prev = (H[k0:last + 1].max(), L[k0:last + 1].min())
    return pd.DataFrame(rows)


def run(out_dir=Path("results/judas_ny_open")):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    T = pd.concat([run_market(m, *v) for m, v in MARKETS.items()], ignore_index=True)
    T.to_parquet(out / "all_trades.parquet", index=False)
    M = (T.day.max() - T.day.min()).days / 30.44
    early = T.day < "2025-01-01"
    keys = ["market", "window_min", "entry_type", "stop", "exit"]
    rows = []
    for k, g in T.groupby(keys, sort=False):
        e = early[g.index]
        p1, p2 = g[e], g[~e]
        yr = g.groupby(g.day.dt.year).r.sum()
        rows.append(dict(zip(keys, k)) | {
            "trades": len(g), "trades_per_month": round(len(g) / M, 1),
            "win_rate_pct": round(100 * (g.pnl_pts > 0).mean(), 1), "avg_r": round(g.r.mean(), 3),
            "avg_r_2021_24": round(p1.r.mean(), 3), "avg_r_2025_26": round(p2.r.mean(), 3),
            "win_rate_2021_24": round(100 * (p1.pnl_pts > 0).mean(), 1),
            "win_rate_2025_26": round(100 * (p2.pnl_pts > 0).mean(), 1),
            "median_risk_pts": round(g.risk_pts.median(), 2),
            "longest_losing_streak": streak((g.pnl_pts <= 0).tolist()),
            "usd_per_micro_per_month": round(g.usd_per_micro.sum() / M, 0),
            "avg_r_without_top10": round(g.drop(g.r.nlargest(10).index).r.mean(), 3),
            "years_positive": f"{int((yr > 0).sum())}/{len(yr)}"})
    G = pd.DataFrame(rows)
    G.to_csv(out / "grid_all.csv", index=False)
    P = (G[G.trades >= 80].sort_values("avg_r_2021_24", ascending=False).groupby(["market", "entry_type"]).head(3))
    P.to_csv(out / "picked_on_2021_24.csv", index=False)
    # by stop family/size: best exit per stop, both markets, 5-min window, all entries
    BS = (G[G.window_min == 5].sort_values("avg_r_2021_24", ascending=False)
          .groupby(["market", "entry_type", "stop"]).head(1).sort_values(["market", "entry_type", "median_risk_pts"]))
    BS.to_csv(out / "by_stop_size.csv", index=False)
    both = G[(G.trades >= 80) & (G.avg_r_2021_24 > 0) & (G.avg_r_2025_26 > 0)].sort_values("avg_r", ascending=False)
    both.to_csv(out / "positive_in_both_periods.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Judas swing at the NY open\n\n```\n" + __doc__ + "```\n\n## Picked on 2021-24\n\n" + _md(P)
                 + "\n\n## Positive in both periods\n\n" + _md(both) + "\n\n## Best exit for each stop size "
                 "(5-minute window)\n\n" + _md(BS) + "\n")
    return G, P, both, BS


if __name__ == "__main__":
    pd.set_option("display.width", 340)
    pd.set_option("display.max_columns", 30)
    G, P, both, BS = run()
    c = ["market", "window_min", "entry_type", "stop", "exit", "trades", "trades_per_month", "win_rate_pct", "avg_r",
         "avg_r_2021_24", "avg_r_2025_26", "median_risk_pts", "longest_losing_streak", "usd_per_micro_per_month",
         "avg_r_without_top10", "years_positive"]
    print(P[c].to_string(index=False))
    print(both[c].head(25).to_string(index=False))
    print(len(G), "combos;", ((G.avg_r > 0)).groupby(G.market).sum().to_dict(), "positive overall")
