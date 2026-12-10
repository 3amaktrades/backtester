"""Tighter stop with more micros (same $ risk) for the NQ + ES first-tap plan on one 150k account.

Current plan: stop at the gap's far edge, 4 MNQ / 4 MES, skip if risk > $3,500.
Example (NQ, bullish gap 18,000-18,100, buy 18,080):
  now       stop 18,000 (80 pts), 4 MNQ, risk ~$640, half at 18,120, runner 18,240.
  50% stop  stop 18,040 (40 pts), 8 MNQ, risk ~$640, half at 18,100, runner 18,160.
The trade list stays the same (same taps, same entries, same skip rule on the edge-stop risk); only the stop moves
closer and the micros go up so the $ risk stays about the same (rounded down to whole micros).
Variants: stop at 75% / 50% / 33% of the distance to the edge, and a fixed maximum stop in points (NQ 50/75/100,
ES 20/30/40: the stop is the edge or that many points, whichever is closer).
Exits: half the micros at 0.5R, stop to breakeven, rest at 2R, R measured from the NEW stop.
Account: $7,500 EOD trailing max loss (open drawdown counted), $4,500 daily limit. Commission PLACEHOLDER $0.62/side.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies.daily_fvg_first_touch import _md
from backtester.studies.daily_fvg_gold import _Instrument

OUT = Path("results/es_ym_daily_fvg/nq_and_es/tight_stop")
BASE_MICROS, CAP, MAX_MICROS = 4, 3500, 80
MARKETS = {
    "NQ": ("data/raw/NQ.v.0_ohlcv-1m", Path("results/nq_daily_fvg/ltf_fvg_targets/entries_with_fvg_targets.csv"),
           "S2", 0.25, 2.0, (50, 75, 100)),
    "ES": ("data/raw/ES.v.0_ohlcv-1m", Path("results/es_ym_daily_fvg/es_basic_idea/entries.csv"),
           "A_1m", 0.25, 5.0, (20, 30, 40)),
}


def sized(L, edge_dist, pt):
    """Keep the $ risk of the 4-micro edge-stop trade; skip trades the current plan skips."""
    out = []
    for r in L.itertuples(index=False):
        d0 = edge_dist[r.fvg_id]
        budget = BASE_MICROS * (d0 * pt + mp.COMM_RT)
        if budget > CAP:
            continue
        n = int(min(budget // (r.stop_pts * pt + mp.COMM_RT), MAX_MICROS))
        if n < 2:
            continue
        k1, k2 = n // 2, n - n // 2
        pnl = (k1 * (r.leg1_pts * pt - mp.COMM_RT - r.roll1 * (mp.COMM_RT + 0.5))
               + k2 * (r.leg2_pts * pt - mp.COMM_RT - r.roll2 * (mp.COMM_RT + 0.5)))
        out.append({**r._asdict(), "micros": n, "risk_usd": round(n * (r.stop_pts * pt + mp.COMM_RT), 2),
                    "pnl_usd": round(pnl, 2)})
    T = pd.DataFrame(out)
    T["entry_time"], T["exit_time"] = pd.to_datetime(T.entry_time), pd.to_datetime(T.exit_time)
    T["pt"], T["R"] = pt, T.pnl_usd / T.risk_usd
    return T


def run(out_dir=OUT) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    span_m = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44
    variants = {}
    for m, (path, entries, level, tick, pt, fixed_pts) in MARKETS.items():
        raw = load_bars(path)
        adj, _ = back_adjust(raw)
        f = pd.read_csv(entries)
        f = f[(f.level == level) | (f.get("setup", pd.Series(dtype=str)) == level)]
        f = f[f.touch_session.isin(mp.NIGHT)].drop_duplicates("fvg_id")
        edge = (f.entry - f.far).clip(lower=0)
        f = f[edge > 0]
        edge_dist = dict(zip(f.fvg_id, f.entry - f.far))
        plans = {"edge (now)": f.far}
        for frac in (0.75, 0.5, 0.33):
            plans[f"{int(frac * 100)}% of edge distance"] = f.entry - frac * (f.entry - f.far)
        for i, x in enumerate(fixed_pts):
            plans[f"max {['small', 'medium', 'large'][i]} fixed stop (NQ {MARKETS['NQ'][5][i]} / ES {MARKETS['ES'][5][i]} pts)"] = \
                np.maximum(f.far, f.entry - x)
        with _Instrument(tick, pt):
            for name, far in plans.items():
                L = mp.legs(adj, raw, f.assign(far=far), buf=0)
                T = sized(L, edge_dist, pt).assign(market=m)
                T.to_csv(out / f"{m.lower()}_{name.split(' (')[0].replace(' ', '_').replace('%', 'pct')}.csv", index=False)
                variants.setdefault(name, []).append(T)
    rows = []
    for name, parts in variants.items():
        T = pd.concat(parts)
        r = ne.account_row(name, T, span_m)
        r.update({"avg_R": round(T.R.mean(), 3), "median_micros_nq": int(T[T.market == "NQ"].micros.median()),
                  "median_micros_es": int(T[T.market == "ES"].micros.median()),
                  "median_stop_nq_pts": round(T[T.market == "NQ"].stop_pts.median(), 0),
                  "median_stop_es_pts": round(T[T.market == "ES"].stop_pts.median(), 0),
                  "full_stop_pct": round(100 * (T.leg1_pts < 0).mean(), 0),
                  "median_risk_usd": round(T.risk_usd.median(), 0)})
        rows.append(r)
    G = pd.DataFrame(rows)
    G.to_csv(out / "tight_stops.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Tighter stop, more micros, same $ risk (NQ + ES plan)\n\n```\n" + __doc__ + "```\n\n" + _md(G) + "\n")
    return {"G": G}


if __name__ == "__main__":
    pd.set_option("display.width", 330)
    G = run()["G"]
    print(G[["plan", "median_stop_nq_pts", "median_stop_es_pts", "median_micros_nq", "median_micros_es",
             "median_risk_usd", "trades", "trades_per_month", "green_pct", "full_stop_pct", "avg_R", "usd_per_month",
             "worst_dip_usd", "account_breaks", "longest_losing_streak", "worst_month_usd", "usd_2022", "usd_2023",
             "usd_2024", "usd_2025", "usd_2026"]].to_string(index=False))
