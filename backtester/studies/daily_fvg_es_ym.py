"""The final NQ plan on ES (MES micros) and YM (MYM micros), compared with NQ.

1. Basic setup, same rules as NQ (see daily_fvg_gold): first tap of a daily FVG, 1m IFVG, buy at the next 1-minute
   open, stop at the gap's far edge, half at 0.5R then breakeven, rest at 2R. 4 micros, skip if risk > $3,500,
   150k account rules. MES = $5/pt (tick 0.25), MYM = $0.50/pt (tick 1). Commission PLACEHOLDER $0.62/side/micro.
2. Raw bounce off the first tap (see daily_fvg_bounce_compare), in daily-ATR units, next to NQ.
3. Same-night overlap: how often an ES / YM trade is open at the same time as an NQ trade (stacked risk).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from backtester.studies import daily_fvg_bounce_compare as bc
from backtester.studies import daily_fvg_gold as g
from backtester.studies.daily_fvg_first_touch import _md

MARKETS = {"ES": ("data/raw/ES.v.0_ohlcv-1m", 0.25, 5.0, "MES"), "YM": ("data/raw/YM.v.0_ohlcv-1m", 1.0, 0.5, "MYM")}
NQ_TRADES = g.NQ_TRADES


def overlap(nq, other):
    """Share of the other market's trades that were open at the same time as an NQ trade, and how often both
    lost on the same overlap."""
    rows = []
    for r in other.itertuples(index=False):
        o = nq[(nq.entry_time < r.exit_time) & (nq.exit_time > r.entry_time)]
        rows.append({"entry_time": r.entry_time, "overlaps_nq": len(o) > 0, "same_gap_day": bool(
            (o.entry_time.dt.date == r.entry_time.date()).any()), "pnl_usd": r.pnl_usd,
            "nq_pnl_usd": o.pnl_usd.sum() if len(o) else 0.0})
    x = pd.DataFrame(rows)
    both_lost = x[x.overlaps_nq & (x.pnl_usd < 0) & (x.nq_pnl_usd < 0)]
    return x, {"trades": len(x), "open_while_nq_trade_open_pct": round(100 * x.overlaps_nq.mean(), 1),
               "both_lost_together": len(both_lost),
               "worst_combined_loss_usd": round((both_lost.pnl_usd + both_lost.nq_pnl_usd).min(), 0)
               if len(both_lost) else 0}


def run(out_dir=Path("results/es_ym_daily_fvg")) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nq = pd.read_csv(NQ_TRADES, parse_dates=["entry_time", "exit_time"])
    res, ov_rows = {}, []
    for m, (path, tick, pt, micro) in MARKETS.items():
        r = g.run(data_dir=path, out_dir=out / f"{m.lower()}_basic_idea", tick=tick, pt=pt, label=m, micro=micro)
        res[m] = r["G"]
        T = pd.read_csv(out / f"{m.lower()}_basic_idea/trades_overnight_4_{micro.lower()}.csv",
                        parse_dates=["entry_time", "exit_time"])
        x, s = overlap(nq, T)
        x.to_csv(out / f"{m.lower()}_overlap_with_nq.csv", index=False)
        ov_rows.append({"market": m, **s})
    OV = pd.DataFrame(ov_rows)
    OV.to_csv(out / "overlap_with_nq.csv", index=False)
    bounce = bc.run(out_dir=out / "bounce_vs_nq", markets={"NQ": "data/raw/NQ.v.0_ohlcv-1m",
                                                           "ES": MARKETS["ES"][0], "YM": MARKETS["YM"][0]})
    G = pd.concat([res["ES"], res["YM"].iloc[1:]], ignore_index=True)
    G.to_csv(out / "es_ym_vs_nq.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# ES and YM vs NQ\n\n```\n" + __doc__ + "```\n\n## Basic setup\n\n" + _md(G.T.reset_index())
                 + "\n\n## Same-night overlap with NQ trades\n\n" + _md(OV) + "\n\n")
        for k, t in bounce.items():
            fh.write(f"## Raw bounce: {k}\n\n{_md(t)}\n\n")
    return {"G": G, "OV": OV, "bounce": bounce}


if __name__ == "__main__":
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    r = run()
    print(r["G"].T.to_string())
    print(r["OV"].to_string(index=False))
    for k in ("overall", "tap_time", "touch_session", "gap_size"):
        print(r["bounce"][k][[c for c in r["bounce"][k].columns if c in ("market", "tap_time", "touch_session", "gap_size", "taps", "tap_day_held_pct", "median_bounce_atr", "bounced_0.25_ATR_pct", "bounced_0.5_ATR_pct", "bounced_1.0_ATR_pct")]].to_string(index=False))
