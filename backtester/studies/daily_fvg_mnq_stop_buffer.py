"""Stop placement for the 150k MNQ plan: stop exactly at the daily gap's far edge vs 5 / 10 / 20 pts past it.

Plan: 4 MNQ, overnight taps, skip if risk > $3,500, 2 micros sell at 0.5R, stop to breakeven, 2 run to 2R.
Example, bullish gap 18,000-18,100, buy 18,080:
  buffer 20  stop 17,980 (100 pts)  0.5R = 18,130  2R = 18,280   (the plan so far)
  buffer 0   stop 18,000 ( 80 pts)  0.5R = 18,120  2R = 18,240   ("targets move": R shrinks with the stop)
  buffer 0   stop 18,000 ( 80 pts)  0.5R = 18,130  2R = 18,280   ("targets fixed": same targets as buffer 20)
A stop fills 1 tick through the level (with gaps at the open filled at the open).
"Wicked out then would have won": stopped with this buffer, but the same trade with the 20-pt stop ended green.
Account: $7,500 max loss trailing end of day (open-trade drawdown counted), $4,500 daily limit.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies.daily_fvg_first_touch import _md
from backtester.studies.daily_fvg_mnq_eod import account_eod
from backtester.studies.daily_fvg_mnq_prop import NIGHT, R, legs, size_trades

MICROS, CAP = 4, 3500


def _streak(p):
    s = b = 0
    for x in p:
        s = s + 1 if x <= 0 else 0
        b = max(b, s)
    return b


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir=R / "mnq_prop_account_150k/stop_buffer") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, _ = back_adjust(raw)
    span_m = (adj.index[-1] - adj.index[0]).days / 30.44
    fills = pd.read_csv(R / "ltf_fvg_targets/entries_with_fvg_targets.csv")
    fills = fills[(fills.setup == "S2") & fills.touch_session.isin(NIGHT)]
    ref = legs(adj, raw, fills, buf=20)
    ref_green = ref.set_index("fvg_id").leg1_pts.gt(0)
    rows = []
    for buf in (0, 5, 10, 20):
        for mode in (("targets move", None), ("targets fixed", 20)) if buf != 20 else (("targets move", None),):
            L = legs(adj, raw, fills, buf=buf, target_buf=mode[1])
            T = size_trades(L, CAP, fixed=(MICROS, CAP))
            name = f"buffer{buf}_{mode[0].replace(' ', '_')}"
            T.to_csv(out / f"trades_{name}.csv", index=False)
            a = account_eod(T, daily_limit=True, count_open=True, max_loss=7500.0, daily=4500.0, goal=7500)
            p = T.sort_values("exit_time").pnl_usd
            stopped = T[(T.leg1_pts < 0)]
            wick = stopped.fvg_id.map(ref_green).fillna(False)
            rows.append({"stop_past_far_edge_pts": buf, "targets": mode[0] if buf != 20 else "-",
                         "trades": len(T), "skipped_risk_over_3500": int((L.stop_pts * 2 * MICROS > CAP).sum()),
                         "median_stop_pts": round(T.stop_pts.median(), 0), "median_risk_usd": round(T.risk_usd.median(), 0),
                         "green_pct": round(100 * (p > 0).mean(), 1), "full_stops": len(stopped),
                         "wicked_out_then_would_have_won": int(wick.sum()),
                         "longest_losing_streak": _streak(p), "usd_per_trade": round(p.mean(), 0),
                         "usd_per_month": round(a["net_usd"] / span_m, 0), "worst_dip_usd": a["worst_drawdown_usd"],
                         "account_breaks": a["account_breaks"], "median_days_to_+7500": a["median_days_to_goal"]})
    G = pd.DataFrame(rows)
    G.to_csv(out / "stop_buffer.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Stop at the gap edge vs a buffer past it (150k plan)\n\n```\n" + __doc__ + "```\n\n" + _md(G) + "\n")
    return {"G": G}


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    print(run()["G"].to_string(index=False))
