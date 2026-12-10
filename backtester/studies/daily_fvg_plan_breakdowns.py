"""Breakdowns of the current plan (150k, flat by 4 PM): 4 MNQ + 4 MES, 1 of 4 sold at 0.5R, 3 run to 2R with
breakeven, followers on, skip risk > $3,500. Trades = flat_by_4pm/trades_picked_plan_2.csv.
Follower trades take the direction and gap size of the LEADER's gap (they have no gap of their own).
Gap size: small < 0.15 x daily range (ATR), medium 0.15-0.35, big > 0.35. Weekday/month = trading day of entry.
$/mo = that group's total / 60 months (how much it adds to the plan per month).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies import daily_fvg_plan_tweaks as pt

SRC = pt.EI / "flat_by_4pm" / "trades_picked_plan_2.csv"
OUT = pt.EI / "flat_by_4pm" / "breakdowns"


def gaps(path, level):
    E = pd.read_csv(path)
    E = E[(E.level == level) | (E.get("setup", pd.Series(dtype=str)) == level)].drop_duplicates("fvg_id")
    return E.set_index("fvg_id")[["direction", "size_pts", "atr"]]


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    T = pd.read_csv(SRC, parse_dates=["entry_time", "exit_time"])
    g_nq, g_es = gaps(ne.NQ_E, "S2"), gaps(ne.ES_DIR / "entries.csv", "A_1m")
    use_nq = ((T.market == "NQ") & (T.kind == "own")) | ((T.market == "ES") & (T.kind == "follower"))
    info = pd.concat([g_nq.reindex(T.fvg_id[use_nq]).set_axis(T.index[use_nq]),
                      g_es.reindex(T.fvg_id[~use_nq]).set_axis(T.index[~use_nq])]).sort_index()
    T = T.join(info)
    T["gap_size"] = pd.cut(T.size_pts / T.atr, [0, 0.15, 0.35, np.inf], labels=["small", "medium", "big"]).astype(str)
    td = T.entry_time + pd.Timedelta(hours=6)
    T["weekday"], T["month"] = td.dt.day_name(), td.dt.month_name()
    T["normal_or_follower"] = T.kind.map({"own": "normal", "follower": "follower"})
    span = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44
    order = {"weekday": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
             "month": list(pd.date_range("2024-01-01", periods=12, freq="MS").month_name()),
             "touch_session": ["asia", "london", "ny_premarket"], "gap_size": ["small", "medium", "big"]}
    rows = []
    for by in ("direction", "market", "normal_or_follower", "touch_session", "gap_size", "weekday", "month"):
        for k, g in T.groupby(by):
            y = g.groupby(g.exit_time.dt.year).pnl_usd.sum()
            rows.append({"split": by, "group": k, "trades": len(g), "green_pct": round(100 * (g.pnl_usd > 0).mean()),
                         "avg_R": round(g.R.mean(), 2), "usd_per_month": round(g.pnl_usd.sum() / span),
                         "years_green": f"{int((y > 0).sum())}/{len(y)}"})
    R = pd.DataFrame(rows)
    R["o"] = [order.get(s, []).index(g) if g in order.get(s, []) else 0 for s, g in zip(R.split, R.group)]
    R = R.sort_values(["split", "o"], key=lambda c: c if c.name == "o" else c.map(
        {s: i for i, s in enumerate(["direction", "market", "normal_or_follower", "touch_session", "gap_size", "weekday", "month"])})).drop(columns="o")
    # direction x market
    X = T.groupby(["market", "direction"]).apply(lambda g: pd.Series({"trades": len(g), "green_pct": round(100 * (g.pnl_usd > 0).mean()),
        "avg_R": round(g.R.mean(), 2), "usd_per_month": round(g.pnl_usd.sum() / span)}), include_groups=False).reset_index()
    pt._write(OUT, "Current plan broken down", __doc__, {"breakdowns": R, "market_x_direction": X})
    T.to_csv(OUT / "trades_with_labels.csv", index=False)
    return R, X, T


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    R, X, T = run()
    print(R.to_string(index=False)); print(X.to_string(index=False)); print(len(T), T.pnl_usd.sum() / 59.9)
