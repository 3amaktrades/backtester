"""First reaction off the first tap of a clean (never touched) daily FVG, plus setup frequency.

First reaction leg (per tapped FVG):
  start  = the first 1-minute bar that trades into the gap; entry reference is
           the touch price (near edge, or the open if the bar opened inside).
  end    = the first of
           (a) RETEST: after price has moved at least LEAVE points away from the
               touch price, it trades back to the touch price (the first reaction
               is over and the gap is being retested), or
           (b) BREACH: price trades beyond the gap's far edge, or
           (c) a 20-trading-day cap.
  run    = furthest move in the gap's direction from the touch price during the leg.
  drawdown   = furthest move against the touch price during the leg (into/through the gap).

Bar-order rule: favourable moves count from the bar after the tap bar; adverse
moves include the tap bar. On the bar that ends the leg, only its adverse side
counts (we can't know whether its high came before its low).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies.daily_fvg_first_touch import (
    SESSION_ORDER, _md, build_daily, detect_daily_fvgs, first_touch,
)

LEAVE = 10.0          # points price must move away before a return counts as a retest
# Leg definitions compared: retest after 10 / 25 / 50 pts away, or no retest rule
# at all (leg only ends when the far edge is breached or after 20 trading days).
LEAVES = [10.0, 25.0, 50.0, np.inf]


def leave_label(v: float) -> str:
    return "until_far_edge_breach" if np.isinf(v) else f"retest_after_{int(v)}pts"
CAP_DAYS = 20
THRESHOLDS = [10, 20, 30, 40, 50, 60, 75, 100, 125, 150, 200, 300]


def first_reaction(adj: pd.DataFrame, daily: pd.DataFrame, touches: pd.DataFrame, leave: float = LEAVE) -> pd.DataFrame:
    h, l = adj["high"].to_numpy(), adj["low"].to_numpy()
    t_ns = adj.index.asi8
    day_first_i, day_last_i = daily["first_i"].to_numpy(), daily["last_i"].to_numpy()
    rows = []
    for r in touches[touches.touched].itertuples(index=False):
        t0 = int(adj.index.searchsorted(pd.Timestamp(r.touch_time_utc)))
        if r.direction == "bullish":
            L, H, P, far = l, h, r.touch_price, r.bottom
        else:
            L, H, P, far = -h, -l, -r.touch_price, -r.top
        td_k = int(np.searchsorted(day_first_i, t0, side="right") - 1)
        cap = day_last_i[min(td_k + CAP_DAYS - 1, len(day_last_i) - 1)] + 1
        Ls, Hs = L[t0:cap], H[t0:cap]
        Hf = Hs.copy()
        Hf[0] = -np.inf                       # tap bar's high doesn't count as favourable
        left = np.maximum.accumulate(Hf) >= P + leave
        left_prev = np.r_[False, left[:-1]]   # had left on an EARLIER bar
        retest = left_prev & (Ls <= P)
        breach = Ls < far
        ends = [np.argmax(x) for x in (retest, breach) if x.any()]
        end = min(ends) if ends else len(Ls) - 1
        if not ends:
            reason = "cap_20d" if cap < len(L) else "end_of_data"
        elif retest.any() and np.argmax(retest) == end:
            reason = "retest"
        else:
            reason = "breach"
        fav = Hf[1:end] if (ends and end > 0) else Hf[1:end + 1]   # exclude ending bar's favourable side
        run = max(float(fav.max()) - P, 0.0) if len(fav) else 0.0
        drawdown = max(P - float(Ls[:end + 1].min()), 0.0)
        # time to each threshold within the leg, and drawdown taken before it
        rec = {"fvg_id": r.fvg_id, "direction": r.direction, "touch_session": r.touch_session,
               "touch_time_ny": r.touch_time_ny, "touch_date": r.touch_trading_date, "size_pts": r.size_pts,
               "touch_price_native": r.touch_price - (r.top - r.native_top),
               "end_reason": reason, "run_pts": run, "drawdown_pts": drawdown,
               "run_pct_of_gap": run / r.size_pts * 100 if r.size_pts > 0 else np.nan,
               "leg_minutes": (t_ns[t0 + end] - t_ns[t0]) / 60e9}
        if len(fav):
            peak = 1 + int(np.argmax(fav))
            rec["minutes_to_peak"] = (t_ns[t0 + peak] - t_ns[t0]) / 60e9
            rec["drawdown_before_peak_pts"] = max(P - float(Ls[:peak + 1].min()), 0.0)
        for X in THRESHOLDS:
            hit = fav >= P + X
            if hit.any():
                j = 1 + int(np.argmax(hit))
                rec[f"min_to_{X}"] = (t_ns[t0 + j] - t_ns[t0]) / 60e9
                rec[f"drawdown_before_{X}"] = max(P - float(Ls[:j + 1].min()), 0.0)
        rows.append(rec)
    return pd.DataFrame(rows)


def _groups(df):
    for d in ("all", "bullish", "bearish"):
        g = df if d == "all" else df[df.direction == d]
        yield d, "all", g
        for s in SESSION_ORDER:
            gs = g[g.touch_session == s]
            if len(gs):
                yield d, s, gs


def _q(x, p):
    x = x.dropna()
    return round(float(x.quantile(p)), 1) if len(x) else np.nan


def summarize(fr: pd.DataFrame, touches: pd.DataFrame) -> dict[str, pd.DataFrame]:
    out = {}
    rows = []
    for d, s, g in _groups(fr):
        rows.append({"direction": d, "session": s, "n": len(g),
                     "run_avg": round(g.run_pts.mean(), 1), "run_median": _q(g.run_pts, .5),
                     "run_p25": _q(g.run_pts, .25), "run_p75": _q(g.run_pts, .75),
                     "run_min": round(g.run_pts.min(), 1), "run_max": round(g.run_pts.max(), 1),
                     "drawdown_avg": round(g.drawdown_pts.mean(), 1), "drawdown_median": _q(g.drawdown_pts, .5),
                     "drawdown_p75": _q(g.drawdown_pts, .75), "drawdown_p90": _q(g.drawdown_pts, .9),
                     "drawdown_min": round(g.drawdown_pts.min(), 1), "drawdown_max": round(g.drawdown_pts.max(), 1),
                     "run_over_drawdown_median": round((g.run_pts / g.drawdown_pts.clip(lower=1)).median(), 2),
                     "median_minutes_to_peak": _q(g.minutes_to_peak, .5),
                     "median_leg_minutes": _q(g.leg_minutes, .5),
                     "ended_by_retest_pct": round(100 * g.end_reason.eq("retest").mean(), 1),
                     "ended_by_breach_pct": round(100 * g.end_reason.eq("breach").mean(), 1),
                     "no_end_within_20d_pct": round(100 * g.end_reason.isin(["cap_20d", "end_of_data"]).mean(), 1)})
    out["first_reaction"] = pd.DataFrame(rows)

    rows = []
    for d, s, g in _groups(fr):
        row = {"direction": d, "session": s, "n": len(g)}
        for X in THRESHOLDS:
            row[f"p{X}"] = round(100 * (g.run_pts >= X).mean(), 1)
        rows.append(row)
    out["threshold_prob"] = pd.DataFrame(rows)

    rows = []
    for X in THRESHOLDS:
        for d, s, g in _groups(fr):
            hit = g[g.run_pts >= X]
            rows.append({"threshold": X, "direction": d, "session": s, "n": len(g),
                         "reached_pct": round(100 * len(hit) / len(g), 1) if len(g) else np.nan,
                         "median_minutes": _q(hit[f"min_to_{X}"], .5) if len(hit) else np.nan,
                         "p75_minutes": _q(hit[f"min_to_{X}"], .75) if len(hit) else np.nan,
                         "median_drawdown_before": _q(hit[f"drawdown_before_{X}"], .5) if len(hit) else np.nan,
                         "p75_drawdown_before": _q(hit[f"drawdown_before_{X}"], .75) if len(hit) else np.nan,
                         "p90_drawdown_before": _q(hit[f"drawdown_before_{X}"], .9) if len(hit) else np.nan})
    out["time_and_drawdown_to_threshold"] = pd.DataFrame(rows)

    # how often each run size comes with how much drawdown (all, by drawdown bucket)
    bins = [-0.01, 10, 25, 50, 75, 100, 150, 1e9]
    labels = ["0-10", "10-25", "25-50", "50-75", "75-100", "100-150", ">150"]
    rows = []
    for d in ("all", "bullish", "bearish"):
        g = fr if d == "all" else fr[fr.direction == d]
        for lab, gg in g.groupby(pd.cut(g.drawdown_pts, bins, labels=labels), observed=False):
            rows.append({"direction": d, "drawdown_bucket_pts": lab, "n": len(gg),
                         "share_pct": round(100 * len(gg) / len(g), 1),
                         "run_median": _q(gg.run_pts, .5),
                         "p50_run_pct": round(100 * (gg.run_pts >= 50).mean(), 1) if len(gg) else np.nan,
                         "p100_run_pct": round(100 * (gg.run_pts >= 100).mean(), 1) if len(gg) else np.nan})
    out["run_by_drawdown"] = pd.DataFrame(rows)
    out["frequency"] = frequency(touches)
    return out


def frequency(touches: pd.DataFrame) -> pd.DataFrame:
    """Setups (first taps) per week / month / quarter, counting empty periods as zero."""
    t = touches[touches.touched].copy()
    t["d"] = pd.to_datetime(t.touch_trading_date)
    start = pd.to_datetime(touches.formation_date).min()
    end = pd.to_datetime(t.d).max()
    rows = []
    for per, freq in (("week", "W-FRI"), ("month", "M"), ("quarter", "Q")):
        periods = pd.period_range(start, end, freq=freq)
        for d in ("all", "bullish", "bearish"):
            g = t if d == "all" else t[t.direction == d]
            c = g.d.dt.to_period(freq).value_counts().reindex(periods, fill_value=0)
            c = c.iloc[1:-1] if len(c) > 2 else c  # drop partial first/last periods
            rows.append({"period": per, "direction": d, "periods": len(c),
                         "avg": round(c.mean(), 2), "median": c.median(), "min": int(c.min()), "max": int(c.max()),
                         "pct_periods_with_zero": round(100 * (c == 0).mean(), 1),
                         "pct_periods_with_1plus": round(100 * (c >= 1).mean(), 1),
                         "pct_periods_with_2plus": round(100 * (c >= 2).mean(), 1),
                         "pct_periods_with_3plus": round(100 * (c >= 3).mean(), 1)})
    return pd.DataFrame(rows)


def counts_table(touches: pd.DataFrame) -> pd.DataFrame:
    t = touches[touches.touched].copy()
    t["quarter"] = pd.to_datetime(t.touch_trading_date).dt.to_period("Q").astype(str)
    return t.pivot_table(index="quarter", columns="direction", values="fvg_id", aggfunc="count", fill_value=0) \
        .assign(total=lambda x: x.sum(axis=1)).reset_index()


DEFINITIONS = f"""## Definitions

- Clean gap: a newly formed daily FVG (18:00-17:00 New York candles, back-adjusted at rolls), confirmed
  at candle 3's close, never traded into before. Only its FIRST tap is used.
- Touch price: the gap's near edge (or the tap bar's open if it opened inside the gap).
- First reaction leg: from the tap until price either comes back to the touch price after first moving
  at least N pts away (retest), or trades beyond the far edge (breach), capped at {CAP_DAYS} trading days.
  Four leg definitions are reported (column `leg`): retest after 10, 25 or 50 pts away, and
  `until_far_edge_breach`, which ignores retests and runs until the gap fails (or 20 days).
- Run = furthest move in the gap's direction from the touch price during that leg.
  Drawdown = furthest move against the touch price during the leg.
- Threshold % = share of first reactions whose run reached X points. Time and drawdown to threshold are
  measured from the tap to the first bar reaching X, among those that got there.
- Frequency counts first taps by the trading day they happened, per Mon-Fri week, calendar month and
  quarter, with empty periods counted as zero. Partial first and last periods are dropped.
- Bar-order rule: favourable moves start on the bar after the tap; the leg's last bar only counts on
  its adverse side. No costs or slippage (descriptive study).

"""


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir="results/nq_daily_fvg/first_reaction_and_frequency") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    touches = first_touch(raw, adj, offset, daily, detect_daily_fvgs(daily))
    touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
    frs, parts = [], {}
    for lv in LEAVES:
        fr = first_reaction(adj, daily, touches, leave=lv).assign(leg=leave_label(lv))
        frs.append(fr)
        for name, t in summarize(fr, touches).items():
            if name == "frequency":
                parts["frequency"] = [t]
                continue
            parts.setdefault(name, []).append(t.assign(leg=leave_label(lv)))
    fr = pd.concat(frs, ignore_index=True)
    fr.to_csv(out_dir / "first_reactions.csv", index=False)
    fr.to_parquet(out_dir / "first_reactions.parquet", index=False)
    tables = {k: pd.concat(v, ignore_index=True)[["leg"] + [c for c in v[0].columns if c != "leg"]]
              if k != "frequency" else v[0] for k, v in parts.items()}
    tables["setups_per_quarter"] = counts_table(touches)
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("# NQ daily FVG: first reaction off the first tap\n\n")
        f.write(f"{len(fr)} first taps of clean daily FVGs, {raw.index[0].date()} to {raw.index[-1].date()}.\n\n")
        f.write(DEFINITIONS)
        f.write("Session rows are in the CSV files; this page shows all / bullish / bearish.\n\n")
        for name, t in tables.items():
            t.to_csv(out_dir / f"summary_{name}.csv", index=False)
            show = t[t.session == "all"] if "session" in t.columns else t
            f.write(f"## {name}\n\n{_md(show)}\n\n")
    return {"fr": fr, "tables": tables}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 60)
    for k, v in res["tables"].items():
        print(f"\n== {k} ==")
        print((v[v.session == "all"] if "session" in v.columns else v).to_string(index=False))
