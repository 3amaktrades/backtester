"""What makes a daily FVG fail on its first tap? (NQ, 305 first taps)

Example: a bullish gap from 18,000 to 18,100. Price comes down from above and taps 18,100.
  HELD    = price bounces 50 pts off its low before ever trading below 18,000 (the far edge).
  PIERCED = price trades below 18,000 before that 50-pt bounce (the whole gap gets run through).
  BROKE   = a daily candle closes below 18,000 within 5 trading days of the tap.
Bearish gaps are the mirror image.

Everything we compare is known AT THE TAP (no future information):
  distance from the all-time high (highest price ever before the tap), and for sells from the
  all-time high too; trend of the daily 20-day average vs the gap's direction; how fast price came
  into the gap (points moved in the 4 hours before the tap, in daily ATRs); the previous day's range
  vs ATR; gap size (points and vs ATR); gap age; session of the tap; news day (CPI/NFP/FOMC);
  volatility (ATR as % of price); weekday; gap direction.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs

T11 = Path("results/nq_daily_fvg/1.1_first_touch/fvgs.parquet")
EVENTS = Path(__file__).parent / "data" / "us_high_impact_events.csv"
BROKE_DAYS = 5


def _rate_table(d, col, outcome):
    g = d.groupby(col, observed=True)[outcome].agg(["size", "mean"])
    g.columns = ["taps", "rate"]
    z = 1.96
    p, n = g.rate, g.taps
    half = z * np.sqrt(p * (1 - p) / n)
    g["rate_pct"] = (100 * p).round(1)
    g["range_95pct"] = [f"{100 * max(a - h, 0):.0f}-{100 * min(a + h, 1):.0f}" for a, h in zip(p, half)]
    return g.drop(columns="rate").reset_index().rename(columns={col: "bucket"}).assign(factor=col)


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir="results/nq_daily_fvg/gap_failure_conditions") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, _ = back_adjust(raw)
    daily = build_daily(adj)
    h = adj["high"].to_numpy()
    lo = adj["low"].to_numpy()
    c = adj["close"].to_numpy()
    t_ns = adj.index.asi8
    atr = st.daily_atr(daily)
    dclose = daily["close"].to_numpy()
    dhigh, dlow = daily["high"].to_numpy(), daily["low"].to_numpy()
    sma = pd.Series(dclose).rolling(20).mean().to_numpy()
    dfi = daily["first_i"].to_numpy()
    run_max = np.maximum.accumulate(h)
    events = pd.read_csv(EVENTS, comment="#")
    ev_dates = set(events.date)

    f = pd.read_parquet(T11)
    f = f[f.touched].copy()
    rows = []
    for r in f.itertuples(index=False):
        t0 = int(adj.index.searchsorted(pd.Timestamp(r.touch_time_utc)))
        bull = r.direction == "bullish"
        k = int(np.searchsorted(dfi, t0, side="right") - 1)        # tap's trading day
        y = k - 1                                                   # last completed day (known at tap)
        far = r.bottom if bull else r.top
        broke = any((dclose[k:k + BROKE_DAYS] < far) if bull else (dclose[k:k + BROKE_DAYS] > far))
        ath = run_max[t0 - 1]
        px = c[t0 - 1]
        lb = int(np.searchsorted(t_ns, t_ns[t0] - 240 * 60_000_000_000))
        approach = (c[lb] - px) if bull else (px - c[lb])          # points travelled INTO the gap in 4h
        slope = (sma[y] - sma[max(y - 5, 0)]) / atr[y]
        sgn = 1 if bull else -1
        tap_ny = pd.Timestamp(r.touch_time_ny)
        rows.append({
            "fvg_id": r.fvg_id, "direction": r.direction, "pierced": bool(r.r50_beyond_far_edge),
            "broke_within_5d": bool(broke), "size_pts": r.size_pts,
            "pct_below_ATH": 100 * (ath - px) / px,
            "new_ATH_in_last_5_days": bool(dhigh[max(y - 4, 0):y + 1].max() >= run_max[dfi[max(y - 4, 0)] - 1]
                                           if dfi[max(y - 4, 0)] > 0 else False),
            "approach_4h_atr": approach / atr[y], "prev_day_range_atr": (dhigh[y] - dlow[y]) / atr[y],
            "gap_vs_atr": r.size_pts / atr[y], "atr_pct": 100 * atr[y] / dclose[y],
            "trend": "ranging" if abs(slope) <= 0.5 else ("trend same way as gap" if np.sign(slope) == sgn
                                                           else "trend against the gap"),
            "gap_age_days": r.trading_days_to_touch, "touch_session": r.touch_session,
            "news_day": "CPI/NFP/FOMC day" if tap_ny.strftime("%Y-%m-%d") in ev_dates else "no major news",
            "weekday": tap_ny.day_name(), "year": tap_ny.year,
        })
    d = pd.DataFrame(rows)
    d["near_ATH"] = pd.cut(d.pct_below_ATH, [-1, 1, 3, 7, 15, 100],
                           labels=["within 1% of ATH", "1-3% below", "3-7% below", "7-15% below", "15%+ below"])
    d["approach_speed"] = pd.qcut(d.approach_4h_atr, 3, labels=["slow drift in", "medium", "fast drive in"])
    d["prev_day_range"] = pd.qcut(d.prev_day_range_atr, 3, labels=["quiet day before", "normal", "big day before"])
    d["gap_size_vs_atr"] = pd.qcut(d.gap_vs_atr, 3, labels=["small gap", "medium gap", "big gap"])
    d["volatility"] = pd.qcut(d.atr_pct, 3, labels=["low", "medium", "high"])
    d["gap_age"] = pd.cut(d.gap_age_days, [-1, 1, 3, 10, 1e9], labels=["1 day", "2-3 days", "4-10 days", "11+ days"])
    d["near_ATH_x_direction"] = d.near_ATH.astype(str) + " / " + d.direction
    factors = ["near_ATH", "near_ATH_x_direction", "new_ATH_in_last_5_days", "direction", "trend", "approach_speed",
               "prev_day_range", "gap_size_vs_atr", "volatility", "gap_age", "touch_session", "news_day", "weekday",
               "year"]
    d.to_csv(out / "taps_with_conditions.csv", index=False)
    tabs = {}
    for oc in ("pierced", "broke_within_5d"):
        t = pd.concat([_rate_table(d, fct, oc) for fct in factors], ignore_index=True)
        t = t[["factor", "bucket", "taps", "rate_pct", "range_95pct"]]
        t.to_csv(out / f"{oc}_rate_by_condition.csv", index=False)
        tabs[oc] = t
    # held vs failed: average conditions side by side
    num = ["pct_below_ATH", "approach_4h_atr", "prev_day_range_atr", "gap_vs_atr", "atr_pct", "gap_age_days", "size_pts"]
    comp = d.groupby("pierced")[num].median().T.round(2)
    comp.columns = ["held (median)", "pierced (median)"]
    comp.to_csv(out / "held_vs_pierced_medians.csv")
    # near-ATH effect inside each gap-size group (so gap size can't explain it)
    d["ath3"] = pd.cut(d.pct_below_ATH, [-1, 3, 7, 100], labels=["within 3% of ATH", "3-7% below", "7%+ below"])
    strat = []
    for oc in ("pierced", "broke_within_5d"):
        t = d.pivot_table(index="gap_size_vs_atr", columns="ath3", values=oc, aggfunc=["mean", "size"], observed=True)
        x = (t["mean"] * 100).round(0).astype(int).astype(str) + "% of " + t["size"].astype(str)
        strat.append(x.reset_index().assign(outcome=oc))
    strat = pd.concat(strat, ignore_index=True)
    strat.columns = [str(c) for c in strat.columns]
    strat.to_csv(out / "near_ATH_within_gap_size.csv", index=False)
    tabs["near_ATH_within_gap_size"] = strat
    base = {"taps": len(d), "pierced_pct": round(100 * d.pierced.mean(), 1),
            "broke_within_5d_pct": round(100 * d.broke_within_5d.mean(), 1)}
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# What makes a daily FVG fail on the first tap?\n\n```\n" + __doc__ + "```\n\n")
        fh.write(f"Overall: {base}\n\nSmall buckets (under ~30 taps) are noisy; the 95% range shows how sure we are.\n\n")
        fh.write("## Held vs pierced: typical conditions at the tap\n\n" + _md(comp.reset_index()) + "\n\n")
        for k, t in tabs.items():
            fh.write(f"## {k} rate by condition\n\n{_md(t)}\n\n")
    return {"d": d, "tabs": tabs, "comp": comp, "base": base}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    print(res["base"])
    print(res["comp"])
    a = res["tabs"]["pierced"].merge(res["tabs"]["broke_within_5d"], on=["factor", "bucket", "taps"],
                                     suffixes=("_pierced", "_broke"))
    print(a.to_string(index=False))
