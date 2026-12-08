"""Highest win rate and shortest losing streak, reward size ignored (but must still make money after costs).

1. Re-runs the 1m-entry setups (5m IFVG context, 1m trigger, see daily_fvg_1m_entry) with SMALL targets:
   0.5R, 0.75R, 1R, 1.5R and fixed 10/20/30/50 pts, with the 5m swing stop (+5/+10), with and without the
   5m volume-imbalance condition.
2. Ranks those together with every combination already saved (Tests 1-3, final_reports metrics) by win rate and
   longest losing streak, keeping only combos with 100+ trades that are profitable after costs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_1m_entry import T3, build
from backtester.studies.daily_fvg_final_reports import metrics
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs, first_touch

STOPS = [("+5", "swing", 5), ("+10", "swing", 10)]
TARGETS = ([(f"{v}R", "r", v) for v in (0.5, 0.75, 1, 1.5)] + [(f"fixed_{v}", "fixed", v) for v in (10, 20, 30, 50)])
COLS = ["source", "setup", "stop", "target", "trades", "trades_per_month", "win_rate_pct", "win_rate_95ci",
        "max_consecutive_losses", "expectancy_usd", "net_profit_usd", "profit_factor", "max_drawdown_usd",
        "avg_R", "oos_expectancy_usd", "years_profitable"]


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir="results/nq_daily_fvg/high_winrate") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    fvgs = detect_daily_fvgs(daily)
    touches = first_touch(raw, adj, offset, daily, fvgs)
    touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
    setups = int(touches.touched.sum())
    span = (adj.index[-1] - adj.index[0]).days
    fills, _ = build(adj, daily, touches)
    fills = fills[fills.stop_ref == "sw5"]
    ss = pd.read_csv(T3 / "signal_status_per_setup.csv")
    vi = ss[ss.model == "VOLUME_IMB_5m"].dropna(subset=["signal_bar"]).set_index("fvg_id").signal_bar
    fills["vi_first"] = fills.fvg_id.map(vi).le(fills.ifvg5_bar).fillna(False).to_numpy()
    tr = st.simulate(adj, raw, fills, stops=STOPS, targets=TARGETS)
    tr = tr.merge(fills[["fvg_id", "level", "vi_first"]].rename(columns={"level": "entry"}), on=["fvg_id", "entry"])
    tr["stop"] = "5m_swing_" + tr.stop
    tr.to_parquet(out / "small_target_trades.parquet", index=False)
    rows = []
    for vi_only in (False, True):
        x = tr[tr.vi_first] if vi_only else tr
        for (e, s_, t_), g in x.groupby(["entry", "stop", "target"]):
            name = ("VI + 5m IFVG + " if vi_only else "5m IFVG + ") + e.split("|")[0]
            rows.append({"source": "new small-target run", "setup": name, "stop": s_, "target": t_,
                         **metrics(g, span, len(daily), setups, float(setups))})
    new = pd.DataFrame(rows)
    old = pd.read_csv("results/nq_daily_fvg/final_reports/metrics_every_combination.csv")
    old = old.assign(source=old.family, setup=old.entry)
    m1 = pd.read_csv("results/nq_daily_fvg/test_1m_entry/all_combinations.csv")
    m1 = m1.assign(source="1m entry study (" + m1["filter"] + ")", setup=m1.entry_model)
    allc = pd.concat([new, old, m1], ignore_index=True)
    allc.to_csv(out / "all_ranked_input.csv", index=False)
    ok = allc[(allc.trades >= 100) & (allc.net_profit_usd > 0) & (allc.expectancy_usd > 0)]
    ok = ok.assign(score=ok.win_rate_pct - 2 * ok.max_consecutive_losses)
    tabs = {
        "top_by_win_rate_profitable": ok.sort_values(["win_rate_pct", "max_consecutive_losses"],
                                                     ascending=[False, True]).head(25)[COLS],
        "top_by_shortest_losing_streak_profitable": ok.sort_values(["max_consecutive_losses", "win_rate_pct"],
                                                                   ascending=[True, False]).head(25)[COLS],
        "steady_profitable_in_every_period": ok[(ok.insample_avg_R > 0) & (ok.validation_avg_R > 0)
                                                & (ok.oos_avg_R > 0)].sort_values("score", ascending=False).head(25)[COLS],
        "new_run_all": new[new.trades >= 100].sort_values("win_rate_pct", ascending=False)[COLS],
    }
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Highest win rate / shortest losing streak (must still make money)\n\n```\n" + __doc__ + "```\n\n")
        for k, t in tabs.items():
            t.to_csv(out / f"{k}.csv", index=False)
            fh.write(f"## {k}\n\n{_md(t.assign(setup=t.setup.astype(str).str.replace('|', '/', regex=False)))}\n\n")
    return tabs


if __name__ == "__main__":
    tabs = run()
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 200)
    for k, v in tabs.items():
        print(f"\n== {k} ==")
        print(v.head(25).to_string(index=False))
