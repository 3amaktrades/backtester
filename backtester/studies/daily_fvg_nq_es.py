"""NQ vs ES side by side with the final plan, and both together on one 150k account.

Plan (both markets): first tap of a daily FVG, overnight taps only, 1m IFVG, buy at the next 1-minute open, stop at
the gap's far edge, half the micros at 0.5R then breakeven, the rest at 2R; skip if the position would risk more
than $3,500. NQ = 4 MNQ ($2/pt). ES = 4 MES or 8 MES ($5/pt; 8 MES risks about the same as 4 MNQ).
Account: $7,500 max loss trailing end of day (open-trade drawdown counted), $4,500 daily limit for the whole
account. In the combined runs both markets trade on the same account; when trades overlap, both are open.
Breakdowns use the trading day the trade was entered on (a Sunday-evening Asia entry counts as Monday).
Gap size: small < 0.15 x daily ATR, big > 0.35 x daily ATR. R = result / risk.
Commission PLACEHOLDER $0.62/side per micro.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.studies import daily_fvg_mnq_eod as eod
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies.daily_fvg_first_touch import _md
from backtester.studies.daily_fvg_gold import _Instrument, _streak

OUT = Path("results/es_ym_daily_fvg/nq_and_es")
NQ_T = Path("results/nq_daily_fvg/mnq_prop_account_150k/stop_buffer/trades_buffer0_targets_move.csv")
NQ_E = Path("results/nq_daily_fvg/ltf_fvg_targets/entries_with_fvg_targets.csv")
ES_DIR = Path("results/es_ym_daily_fvg/es_basic_idea")


def _load(trades, entries, market, pt):
    T = pd.read_csv(trades, parse_dates=["entry_time", "exit_time"])
    E = pd.read_csv(entries)
    E = E[E.level.isin(["A_1m", "S2"])].drop_duplicates("fvg_id")[["fvg_id", "size_pts", "atr"]]
    T = T.merge(E, on="fvg_id", how="left")
    T["market"], T["pt"] = market, pt
    T["R"] = T.pnl_usd / T.risk_usd
    T["gap_size"] = pd.cut(T.size_pts / T.atr, [0, 0.15, 0.35, np.inf], labels=["small", "medium", "big"])
    td = T.entry_time + pd.Timedelta(hours=6)
    T["year"], T["month"], T["weekday"] = T.exit_time.dt.year, T.entry_time.dt.month_name(), td.dt.day_name()
    return T


def _agg(g):
    return pd.Series({"trades": len(g), "green_pct": round(100 * (g.pnl_usd > 0).mean(), 0),
                      "avg_R": round(g.R.mean(), 2), "usd": round(g.pnl_usd.sum(), 0)})


def account_row(name, T, span_m):
    T = T.sort_values("exit_time")
    a = eod.account_eod(T, daily_limit=True, count_open=True, max_loss=7500.0, daily=4500.0, goal=7500)
    m = T.groupby(T.exit_time.dt.to_period("M")).pnl_usd.sum()
    y = T.groupby(T.exit_time.dt.year).pnl_usd.sum()
    return {"plan": name, "trades": len(T), "trades_per_month": round(len(T) / span_m, 1),
            "green_pct": round(100 * (T.pnl_usd > 0).mean(), 1), "longest_losing_streak": _streak(T.pnl_usd),
            "usd_per_month": round(T.pnl_usd.sum() / span_m, 0), "worst_dip_usd": a["worst_drawdown_usd"],
            "account_breaks": a["account_breaks"], "daily_limit_hits": a["daily_limit_hits"],
            "median_days_to_+7500": a["median_days_to_goal"], "green_months_pct": round(100 * (m > 0).mean(), 0),
            "worst_month_usd": round(m.min(), 0), "best_month_usd": round(m.max(), 0),
            **{f"usd_{k}": round(v, 0) for k, v in y.items()}}


def run(out_dir=OUT) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    span_m = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44
    nq = _load(NQ_T, NQ_E, "NQ", 2.0)
    es4 = _load(ES_DIR / "trades_overnight_4_mes.csv", ES_DIR / "entries.csv", "ES", 5.0)
    L = pd.read_csv(ES_DIR / "trade_legs_points.csv", parse_dates=["entry_time", "exit1_time", "exit_time"])
    with _Instrument(0.25, 5.0):
        T8 = mp.size_trades(L[L.touch_session.isin(mp.NIGHT)], 3500, fixed=(8, 3500))
    T8.to_csv(out / "trades_overnight_8_mes.csv", index=False)
    es8 = _load(out / "trades_overnight_8_mes.csv", ES_DIR / "entries.csv", "ES", 5.0)
    both = pd.concat([nq, es4])
    tabs = {}
    for by in ("year", "touch_session", "gap_size", "weekday", "month"):
        t = both.groupby([by, "market"], observed=True).apply(_agg, include_groups=False).unstack("market")
        t.columns = [f"{m}_{c}" for c, m in t.columns]
        t = t[[c for m in ("NQ", "ES") for c in t.columns if c.startswith(m)]]
        if by == "weekday":
            t = t.reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
        if by == "month":
            t = t.reindex(pd.date_range("2024-01-01", periods=12, freq="MS").month_name())
        if by == "touch_session":
            t = t.reindex(["asia", "london", "ny_premarket"])
        tabs[f"by_{by}"] = t.reset_index()
    acct = pd.DataFrame([account_row("NQ only (4 MNQ)", nq, span_m), account_row("ES only (4 MES)", es4, span_m),
                         account_row("ES only (8 MES)", es8, span_m),
                         account_row("NQ 4 MNQ + ES 4 MES, one account", pd.concat([nq, es4]), span_m),
                         account_row("NQ 4 MNQ + ES 8 MES, one account", pd.concat([nq, es8]), span_m)])
    tabs["one_150k_account"] = acct
    # same tap night on both markets
    d_nq = set((nq.entry_time + pd.Timedelta(hours=6)).dt.date)
    d_es = set((es4.entry_time + pd.Timedelta(hours=6)).dt.date)
    tabs["same_day"] = pd.DataFrame([{"nq_trade_days": len(d_nq), "es_trade_days": len(d_es),
                                      "days_with_both": len(d_nq & d_es)}])
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# NQ vs ES, and both on one 150k account\n\n```\n" + __doc__ + "```\n\n")
        for k, t in tabs.items():
            t.to_csv(out / f"{k}.csv", index=False)
            fh.write(f"## {k}\n\n{_md(t)}\n\n")
    return tabs


if __name__ == "__main__":
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    for k, t in run().items():
        print(f"\n== {k} ==")
        print(t.to_string(index=False))
