"""Runner target for the 150k MNQ plan: exactly 2R vs the nearest untaken session high/low.

Plan: 4 MNQ, overnight taps only, skip if risk > $3,500. 2 micros sell at 0.5R, stop to breakeven, the other 2 run to:
  2R                    always 2R (the plan so far)
  session H/L           nearest untaken session high (low for shorts) beyond the 0.5R level; 2R if there is none
  closer of the two     whichever of 2R / session H/L is nearer
  farther of the two    whichever is farther
  session if >= 1R      session H/L when it is at least 1R away, else 2R
Example, bullish gap 18,000-18,100: buy 18,080, stop 17,980 (100 pts). 0.5R = 18,130, 2R = 18,280. If the last
session high is 18,210, "session H/L" sells the runner at 18,210, "farther" at 18,280.
Account: $7,500 max loss trailing end of day (checked with open-trade drawdown), $4,500 daily limit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies.daily_fvg_first_touch import _md
from backtester.studies.daily_fvg_mnq_eod import account_eod
from backtester.studies.daily_fvg_mnq_prop import NIGHT, R, legs, size_trades


def _sess(fr, E, dist):
    v = fr.liq_session
    return v if np.isfinite(v) and v > E + 0.5 * dist + 0.25 else None


RUNNERS = {
    "2R": lambda fr, E, d: E + 2 * d,
    "session H/L": lambda fr, E, d: _sess(fr, E, d) or E + 2 * d,
    "closer of the two": lambda fr, E, d: min(_sess(fr, E, d) or np.inf, E + 2 * d),
    "farther of the two": lambda fr, E, d: max(_sess(fr, E, d) or -np.inf, E + 2 * d),
    "session if >= 1R": lambda fr, E, d: s if (s := _sess(fr, E, d)) and s >= E + d else E + 2 * d,
}


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir=R / "mnq_prop_account_150k/runner_targets") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, _ = back_adjust(raw)
    span_m = (adj.index[-1] - adj.index[0]).days / 30.44
    fills = pd.read_csv(R / "ltf_fvg_targets/entries_with_fvg_targets.csv")
    fills = fills[(fills.setup == "S2") & fills.touch_session.isin(NIGHT)] if "touch_session" in fills else fills
    rows = []
    for name, fn in RUNNERS.items():
        L = legs(adj, raw, fills[fills.setup == "S2"], runner=fn)
        L = L[L.touch_session.isin(NIGHT)]
        has = L.fvg_id.map(fills.set_index("fvg_id").liq_session.notna())
        T = size_trades(L, 3500, fixed=(4, 3500))
        T.to_csv(out / f"trades_{name.replace(' ', '_').replace('/', '').replace('>=', 'ge')}.csv", index=False)
        a = account_eod(T, daily_limit=True, count_open=True, max_loss=7500.0, daily=4500.0, goal=7500)
        p = T.sort_values("exit_time").pnl_usd
        streak = best = 0
        for x in p:
            streak = streak + 1 if x <= 0 else 0
            best = max(best, streak)
        runner = T.leg2_pts > 0
        rows.append({"runner_target": name, "trades": len(T), "green_pct": round(100 * (p > 0).mean(), 1),
                     "runner_hit_target_pct": round(100 * (T.leg2_pts >= T.runner_target_R * T.stop_pts - 0.01).mean(), 1),
                     "median_runner_target_R": round(T.runner_target_R.median(), 2),
                     "usd_per_trade": round(p.mean(), 0), "usd_per_month": round(a["net_usd"] / span_m, 0),
                     "longest_losing_streak": best, "worst_dip_usd": a["worst_drawdown_usd"],
                     "account_breaks": a["account_breaks"], "median_days_to_+7500": a["median_days_to_goal"],
                     "taps_without_session_target": int((~has.fillna(False)).sum())})
    G = pd.DataFrame(rows)
    G.to_csv(out / "runner_targets.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Runner target: 2R vs session high/low (150k plan)\n\n```\n" + __doc__ + "```\n\n" + _md(G) + "\n")
    return {"G": G}


if __name__ == "__main__":
    pd.set_option("display.width", 300)
    print(run()["G"].to_string(index=False))
