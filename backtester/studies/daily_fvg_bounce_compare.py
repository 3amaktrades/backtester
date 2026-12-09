"""Raw bounce off the first tap of a daily FVG, no entry rules: GOLD vs NQ.

Example (gold, bullish gap 2,000-2,010, price comes down from above; daily ATR ~30 pts):
  tap   = price first trades down into 2,010.
  bounce = how far price rises from 2,010 BEFORE it trades through the far edge 2,000 (or within 20 trading days).
  "bounced 0.5 ATR" = it reached 2,025 (2,010 + 15) before going below 2,000.
Sizes are measured in daily ATR (the average daily range, 14 days, on the day the gap formed) and in gap sizes, so
gold and NQ compare fairly even though their points differ (NQ ATR ~300 pts, gold ~30-80 pts).
Also: tap day held = price did not trade through the far edge on the tap day;
      tap day close held = the tap day did not CLOSE beyond the far edge.
Same daily candles (18:00-17:00 New York), same first-tap definition as the NQ study.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_first_reaction import first_reaction
from backtester.studies.daily_fvg_first_touch import SESSION_ORDER, _md, build_daily, detect_daily_fvgs, first_touch

OUT = Path("results/gc_daily_fvg/bounce_vs_nq")
MARKETS = {"NQ": "data/raw/NQ.v.0_ohlcv-1m", "GOLD": "data/raw/GC.v.0_ohlcv-1m"}
ATR_X = [0.1, 0.25, 0.5, 1.0]
GAP_X = [0.5, 1.0, 2.0]
NIGHT = {"asia", "london", "ny_premarket"}


def taps(data_dir):
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    fvgs = detect_daily_fvgs(daily)
    t = first_touch(raw, adj, offset, daily, fvgs)
    t.insert(0, "fvg_id", np.arange(1, len(t) + 1))
    atr = st.daily_atr(daily)
    pos = {d.date(): i for i, d in enumerate(daily.index)}
    t["atr"] = [atr[pos[d]] for d in t.formation_date]
    fr = first_reaction(adj, daily, t, leave=np.inf)
    x = t[t.touched].merge(fr[["fvg_id", "run_pts", "end_reason"]], on="fvg_id")
    x["bounce_atr"] = x.run_pts / x.atr
    x["bounce_gaps"] = x.run_pts / x.size_pts
    x["gap_vs_atr"] = x.size_pts / x.atr
    x["gap_size"] = pd.cut(x.gap_vs_atr, [0, 0.15, 0.35, np.inf], labels=["small gap (<0.15 ATR)",
                                                                       "medium gap", "big gap (>0.35 ATR)"])
    x["tap_time"] = np.where(x.touch_session.isin(NIGHT), "overnight", "NY 09:30-17:00")
    return x


def row(g):
    r = {"taps": len(g),
         "tap_day_held_pct": round(100 * (~g.touchday_full_fill.astype(bool)).mean(), 0),
         "tap_day_close_held_pct": round(100 * (~g.touchday_invalidated_close.astype(bool)).mean(), 0),
         "far_edge_broken_within_20d_pct": round(100 * (g.end_reason == "breach").mean(), 0),
         "median_bounce_atr": round(g.bounce_atr.median(), 2)}
    r.update({f"bounced_{x}_ATR_pct": round(100 * (g.bounce_atr >= x).mean(), 0) for x in ATR_X})
    r.update({f"bounced_{x}x_gap_pct": round(100 * (g.bounce_gaps >= x).mean(), 0) for x in GAP_X})
    return r


def run(out_dir=OUT, markets=None) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = {m: taps(p) for m, p in (markets or MARKETS).items()}
    tabs = {}
    for by in (None, "tap_time", "touch_session", "gap_size", "direction"):
        rows = []
        for m, x in data.items():
            if by is None:
                rows.append({"market": m, **row(x)})
                continue
            order = SESSION_ORDER if by == "touch_session" else sorted(x[by].dropna().unique(), key=str)
            for v in order:
                g = x[x[by] == v]
                if len(g):
                    rows.append({"market": m, by: v, **row(g)})
        t = pd.DataFrame(rows)
        if by:
            t = t.sort_values([by, "market"], key=lambda s: s.map({k: i for i, k in enumerate(SESSION_ORDER)})
                              if s.name == "touch_session" else s)
        tabs[by or "overall"] = t
    for m, x in data.items():
        x.to_csv(out / f"taps_{m.lower()}.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# How much does price bounce off a daily gap's first tap? Gold vs NQ\n\n```\n" + __doc__ + "```\n\n")
        for k, t in tabs.items():
            t.to_csv(out / f"by_{k}.csv", index=False)
            fh.write(f"## {k}\n\n{_md(t)}\n\n")
    return tabs


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 30)
    for k, t in run().items():
        print(f"\n== {k} ==")
        print(t.to_string(index=False))
