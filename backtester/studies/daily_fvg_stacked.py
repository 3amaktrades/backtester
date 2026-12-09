"""Stacked daily FVGs (NQ and ES): more than one same-direction daily gap close together, and how the first-tap
plan does on each.

Example (bullish, price coming down from above; daily ATR 300 pts):
  gap A 18,300-18,400 formed Monday, gap B 18,000-18,150 formed the week before. When A is first tapped, B is
  still untouched and sits 150 pts below A (within 0.5 x ATR) -> A is the TOP gap of a stack.
  Price breaks through A and later taps B for the first time -> B is a DEEPER gap of a stack (the gap above it
  in the stack was already tapped).
Definitions at the moment of the first tap of gap G:
  neighbour  = another same-direction daily gap that formed before the tap and whose nearest edge is within
               0.5 x daily ATR of G (overlapping counts).
  alone      = no neighbour.
  top of stack    = untouched neighbour(s) beyond G (further from price), none already tapped in front of G.
  deeper in stack = a neighbour in front of G (between price and G) was first tapped in the 14 days before G.
Trades: the final first-tap plan (overnight taps, 1m IFVG, stop at gap edge, half 0.5R then breakeven, rest 2R;
4 MNQ / 4 MES) from earlier studies, matched by gap.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs, first_touch
from backtester.studies.daily_fvg_gold import _streak

OUT = Path("results/nq_es_stacked_gaps")
NEAR_ATR = 0.5
FRONT_DAYS = 14
MARKETS = {"NQ": ("data/raw/NQ.v.0_ohlcv-1m", ne.NQ_T, 2.0),
           "ES": ("data/raw/ES.v.0_ohlcv-1m", ne.ES_DIR / "trades_overnight_4_mes.csv", 5.0)}


def classify(path):
    raw = load_bars(path)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    t = first_touch(raw, adj, offset, daily, detect_daily_fvgs(daily))
    t.insert(0, "fvg_id", np.arange(1, len(t) + 1))
    atr = st.daily_atr(daily)
    atr_d = {d.date(): atr[i] for i, d in enumerate(daily.index)}
    t["atr"] = t.formation_date.map(atr_d)
    t["conf"] = pd.to_datetime(t.confirmed_at_utc, utc=True)
    t["tap"] = pd.to_datetime(t.touch_time_utc, utc=True)
    rows = []
    for g in t[t.touched].itertuples(index=False):
        bull = g.direction == "bullish"
        same = t[(t.direction == g.direction) & (t.fvg_id != g.fvg_id) & (t.conf <= g.tap)]
        # bullish frame: near edge = top (price arrives from above), "beyond" = lower
        if bull:
            near, far = g.top, g.bottom
            o_near, o_far = same.top, same.bottom
        else:
            near, far = -g.bottom, -g.top
            o_near, o_far = -same.bottom, -same.top
        lim = NEAR_ATR * g.atr
        # beyond G (further from price), close to or overlapping it, and still untouched when G is tapped
        beyond = same[(o_near < near) & (o_far < far) & (o_near >= far - lim)]
        beyond = beyond[(~beyond.touched) | (beyond.tap > g.tap)]
        # in front of G (between price and G), close to or overlapping it, first tapped before G
        front = same[(o_far > far) & (o_near > near) & (o_far <= near + lim)]
        front = front[front.touched & (front.tap < g.tap) & (front.tap >= g.tap - pd.Timedelta(days=FRONT_DAYS))]
        nb = pd.concat([beyond, front])
        rows.append({"fvg_id": g.fvg_id, "untouched_beyond": len(beyond), "tapped_in_front": len(front),
                     "overlapping_neighbour": bool(((nb.top >= g.bottom) & (nb.bottom <= g.top)).any())})
    c = pd.DataFrame(rows)
    c["stack"] = np.select([c.tapped_in_front > 0, c.untouched_beyond > 0], ["deeper in stack", "top of stack"],
                           "alone")
    return t.merge(c, on="fvg_id", how="right")


def run(out_dir=OUT) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    freq, perf = [], []
    for m, (path, trades, pt) in MARKETS.items():
        c = classify(path)
        c.to_csv(out / f"{m.lower()}_first_taps_stack.csv", index=False)
        for s in ("alone", "top of stack", "deeper in stack"):
            freq.append({"market": m, "stack": s, "first_taps": int((c["stack"] == s).sum()),
                         "pct_of_taps": round(100 * (c["stack"] == s).mean(), 0)})
        freq.append({"market": m, "stack": "(any neighbour overlapping the gap)",
                     "first_taps": int(c.overlapping_neighbour.sum()),
                     "pct_of_taps": round(100 * c.overlapping_neighbour.mean(), 0)})
        T = pd.read_csv(trades, parse_dates=["entry_time", "exit_time"]).merge(c[["fvg_id", "stack"]], on="fvg_id")
        T["R"] = T.pnl_usd / T.risk_usd
        T.to_csv(out / f"{m.lower()}_plan_trades_with_stack.csv", index=False)
        for s, g in T.groupby("stack"):
            y = g.groupby(g.exit_time.dt.year).pnl_usd.sum()
            perf.append({"market": m, "stack": s, "trades": len(g), "green_pct": round(100 * (g.pnl_usd > 0).mean(), 0),
                         "avg_R": round(g.R.mean(), 2), "usd_per_trade": round(g.pnl_usd.mean(), 0),
                         "usd_total": round(g.pnl_usd.sum(), 0),
                         "longest_losing_streak": _streak(g.sort_values("exit_time").pnl_usd),
                         "years_green": f"{int((y > 0).sum())}/{len(y)}"})
    tabs = {"how_often": pd.DataFrame(freq), "plan_results_by_stack": pd.DataFrame(perf)}
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Stacked daily gaps (NQ and ES)\n\n```\n" + __doc__ + "```\n\n")
        for k, t in tabs.items():
            t.to_csv(out / f"{k}.csv", index=False)
            fh.write(f"## {k}\n\n{_md(t)}\n\n")
    return tabs


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    for k, t in run().items():
        print(f"\n== {k} ==")
        print(t.to_string(index=False))
