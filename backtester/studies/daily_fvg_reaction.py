"""Study 1.2: price reaction after the first tap into a daily FVG (NQ).

Same FVG set and first-tap definition as 1.1 (daily_fvg_first_touch).

Two anchors:
  - TOUCH PRICE (executable): bullish = min(tap bar open, gap top), bearish =
    max(tap bar open, gap bottom). This is what a resting limit at the near edge
    would get. All "reaction" numbers use this anchor unless marked otherwise.
  - DEEPEST PENETRATION (descriptive only, uses hindsight): the biggest rebound
    measured from the running extreme reached since the tap. Nobody can enter
    there in real time; it is reported only to describe the move.

To avoid bar-order lookahead, favourable moves are counted from the bar AFTER
the tap bar (the tap bar's high may have printed before it traded down into the
gap), while adverse moves include the tap bar.

Windows are clock time from the tap bar's open: 5m, 15m, 30m, 1h, 2h, 4h,
end of the tap's session, and 24h. "before breach" variants stop at the first
bar that trades beyond the far edge of the gap (that bar's favourable side is
not counted).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import NY, trading_day
from backtester.studies.daily_fvg_first_touch import (
    SESSION_ORDER, SESSIONS, _md, build_daily, detect_daily_fvgs, first_touch,
)

THRESHOLDS = [10, 20, 30, 40, 50, 60, 75, 100, 125, 150, 200, 300]
WINDOWS = [("5m", 5), ("15m", 15), ("30m", 30), ("1h", 60), ("2h", 120), ("4h", 240),
           ("end_of_session", None), ("24h", 1440)]
BREACH_CAP_DAYS = 20  # "until far edge breached" window is capped at 20 trading days


def _session_block_end(adj: pd.DataFrame) -> np.ndarray:
    ny = adj.index.tz_convert(NY)
    mod = np.asarray(ny.hour * 60 + ny.minute)
    tday = np.asarray(trading_day(adj.index))
    n = len(adj)
    sess = np.full(n, -1)
    for j, (_, s0, e0) in enumerate(SESSIONS):
        sess[(mod >= s0) & (mod < e0)] = j
    block = np.r_[0, np.cumsum((sess[1:] != sess[:-1]) | (tday[1:] != tday[:-1]))]
    return np.r_[np.flatnonzero(np.diff(block)), n - 1][block]


def measure(adj: pd.DataFrame, daily: pd.DataFrame, touches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (per FVG x window measurements, per FVG x threshold measurements)."""
    h, l = adj["high"].to_numpy(), adj["low"].to_numpy()
    idx = adj.index
    t_ns = idx.asi8
    n = len(adj)
    block_end = _session_block_end(adj)
    day_first_i = daily["first_i"].to_numpy()
    day_last_i = daily["last_i"].to_numpy()
    win_rows, thr_rows = [], []
    for r in touches[touches.touched].itertuples(index=False):
        t0 = int(idx.searchsorted(pd.Timestamp(r.touch_time_utc)))
        if r.direction == "bullish":
            L, H, P, far = l, h, r.touch_price, r.bottom
        else:  # mirror bearish onto a bullish frame
            L, H, P, far = -h, -l, -r.touch_price, -r.top
        td_k = int(np.searchsorted(day_first_i, t0, side="right") - 1)
        cap_end = day_last_i[min(td_k + BREACH_CAP_DAYS - 1, len(day_last_i) - 1)] + 1
        # first bar trading beyond the far edge (search up to the 20-day cap)
        beyond = L[t0:cap_end] < far
        breach = t0 + int(np.argmax(beyond)) if beyond.any() else None
        base = {"fvg_id": r.fvg_id, "direction": r.direction, "touch_session": r.touch_session,
                "size_pts": r.size_pts}

        ends = {}
        for name, mins in WINDOWS:
            ends[name] = block_end[t0] + 1 if mins is None else \
                int(np.searchsorted(t_ns, t_ns[t0] + mins * 60_000_000_000, side="left"))
        ends["until_breach_20d"] = breach if breach is not None else cap_end

        for name, e in ends.items():
            e = max(e, t0 + 1)
            seg_l = L[t0:e]
            fav = H[t0 + 1:e]
            mfe = max(fav.max() - P, 0.0) if len(fav) else 0.0
            mae = max(P - seg_l.min(), 0.0)
            # descriptive: best rebound off the running extreme of earlier bars
            if len(fav):
                runmin = np.minimum.accumulate(seg_l)[:-1]
                deep = max(float((fav - runmin).max()), 0.0)
            else:
                deep = 0.0
            eb = e if breach is None else min(e, breach)
            fav_b = H[t0 + 1:eb]
            mfe_b = max(fav_b.max() - P, 0.0) if len(fav_b) else 0.0
            win_rows.append({**base, "window": name, "bars": e - t0,
                             "mfe_from_touch": mfe, "drawdown_from_touch": mae,
                             "mfe_before_breach": mfe_b, "breached_in_window": breach is not None and breach < e,
                             "rebound_from_deepest_descriptive": deep})

        # thresholds: first time each is reached (within 24h, and before breach within 20 days)
        e24 = ends["24h"]
        for X in THRESHOLDS:
            rec = {**base, "threshold": X}
            for tag, e in (("24h", e24), ("before_breach_20d", ends["until_breach_20d"])):
                hit = H[t0 + 1:e] >= P + X
                if hit.any():
                    j = t0 + 1 + int(np.argmax(hit))
                    rec[f"reached_{tag}"] = True
                    rec[f"minutes_to_reach_{tag}"] = (t_ns[j] - t_ns[t0]) / 60e9
                    rec[f"drawdown_before_reach_{tag}"] = max(P - L[t0:j + 1].min(), 0.0)  # includes reach bar (conservative)
                else:
                    rec[f"reached_{tag}"] = False
            thr_rows.append(rec)
    return pd.DataFrame(win_rows), pd.DataFrame(thr_rows)


def _stats(x: pd.Series, prefix: str) -> dict:
    x = x.dropna()
    if not len(x):
        return {}
    return {f"{prefix}_avg": round(x.mean(), 1), f"{prefix}_median": round(x.median(), 1),
            f"{prefix}_min": round(x.min(), 1), f"{prefix}_max": round(x.max(), 1)}


def _groups(df: pd.DataFrame):
    for d in ("all", "bullish", "bearish"):
        g = df if d == "all" else df[df.direction == d]
        yield d, "all", g
        for s in SESSION_ORDER:
            gs = g[g.touch_session == s]
            if len(gs):
                yield d, s, gs


def summarize(win: pd.DataFrame, thr: pd.DataFrame) -> dict[str, pd.DataFrame]:
    order = [w for w, _ in WINDOWS] + ["until_breach_20d"]
    out = {}

    rows = []
    for w in order:
        ww = win[win.window == w]
        for d, s, g in _groups(ww):
            rows.append({"window": w, "direction": d, "session": s, "n": len(g),
                         **_stats(g.mfe_from_touch, "mfe"), **_stats(g.drawdown_from_touch, "drawdown"),
                         **_stats(g.mfe_before_breach, "mfe_before_breach"),
                         "breached_pct": round(100 * g.breached_in_window.mean(), 1),
                         **_stats(g.rebound_from_deepest_descriptive, "deepest_rebound_DESCRIPTIVE")})
    out["reaction_by_window"] = pd.DataFrame(rows)

    rows = []
    for w in order:
        ww = win[win.window == w]
        for d, s, g in _groups(ww):
            row = {"window": w, "direction": d, "session": s, "n": len(g)}
            for X in THRESHOLDS:
                row[f"p{X}"] = round(100 * (g.mfe_from_touch >= X).mean(), 1)
            rows.append(row)
    out["threshold_prob_from_touch"] = pd.DataFrame(rows)

    rows = []
    for w in order:
        ww = win[win.window == w]
        for d, s, g in _groups(ww):
            row = {"window": w, "direction": d, "session": s, "n": len(g)}
            for X in THRESHOLDS:
                row[f"p{X}"] = round(100 * (g.mfe_before_breach >= X).mean(), 1)
            rows.append(row)
    out["threshold_prob_before_breach"] = pd.DataFrame(rows)

    rows = []
    for X in THRESHOLDS:
        tx = thr[thr.threshold == X]
        for d, s, g in _groups(tx):
            r24 = g[g.reached_24h]
            rb = g[g.reached_before_breach_20d]
            rows.append({
                "threshold": X, "direction": d, "session": s, "n": len(g),
                "reached_24h_pct": round(100 * g.reached_24h.mean(), 1),
                "reached_before_breach_pct": round(100 * g.reached_before_breach_20d.mean(), 1),
                "median_minutes_to_reach_24h": round(r24.minutes_to_reach_24h.median(), 1) if len(r24) else np.nan,
                "avg_minutes_to_reach_24h": round(r24.minutes_to_reach_24h.mean(), 1) if len(r24) else np.nan,
                "median_minutes_to_reach_before_breach": round(rb.minutes_to_reach_before_breach_20d.median(), 1) if len(rb) else np.nan,
                "median_drawdown_before_reach": round(rb.drawdown_before_reach_before_breach_20d.median(), 1) if len(rb) else np.nan,
                "p75_drawdown_before_reach": round(rb.drawdown_before_reach_before_breach_20d.quantile(.75), 1) if len(rb) else np.nan,
                "p90_drawdown_before_reach": round(rb.drawdown_before_reach_before_breach_20d.quantile(.90), 1) if len(rb) else np.nan,
            })
    out["time_and_drawdown_to_threshold"] = pd.DataFrame(rows)
    return out


DEFINITIONS = """## Definitions

- FVGs and first tap: same as 1.1 (daily candles 18:00-17:00 New York, back-adjusted at rolls, FVG
  confirmed at candle 3's close, first tap = first 1-minute bar trading into the gap).
- Touch price (executable anchor): bullish = min(tap bar open, gap top); bearish = max(tap bar open,
  gap bottom). Every reaction, MFE, drawdown and threshold number is measured from this price.
- Reaction / MFE = furthest move in the gap's direction from the touch price inside the window.
  drawdown = furthest move against it. Within a window they are NOT ordered in time.
- Favourable moves start on the bar after the tap bar (no lookahead on bar order); adverse moves
  include the tap bar.
- Windows: clock time from the tap (5m, 15m, 30m, 1h, 2h, 4h, 24h) and end of the tap's session
  (asia 18-00, london 00-07, ny_premarket 07-09:30, ny_am 09:30-12, ny_lunch 12-13:30, ny_pm 13:30-17).
- Before breach: the window stops at the first bar that trades beyond the gap's far edge.
  `until_breach_20d` runs until that breach with no time limit other than a 20-trading-day cap.
- Threshold probability = % of tapped FVGs whose reaction reached X points in that window.
- Time to threshold = minutes from the tap to the first bar reaching touch price + X.
  drawdown before reach = drawdown taken from the touch price up to and including that bar (conservative).
- deepest_rebound_DESCRIPTIVE = biggest bounce off the deepest point reached since the tap. It uses
  hindsight (you can't know the low while it forms). It is NOT an executable entry.
- No costs or slippage: this is a descriptive study.

"""


def run(data_dir: str | Path = "data/raw/NQ.v.0_ohlcv-1m",
        out_dir: str | Path = "results/nq_daily_fvg/1.2_price_reaction") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    fvgs = detect_daily_fvgs(daily)
    touches = first_touch(raw, adj, offset, daily, fvgs)
    touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
    win, thr = measure(adj, daily, touches)
    win.to_csv(out_dir / "reaction_by_window_per_fvg.csv", index=False)
    thr.to_csv(out_dir / "thresholds_per_fvg.csv", index=False)
    # wide per-FVG file: one row per FVG with MFE/drawdown per window
    wide = win.pivot(index="fvg_id", columns="window",
                     values=["mfe_from_touch", "drawdown_from_touch", "mfe_before_breach"])
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    keep = ["fvg_id", "direction", "formation_date", "top", "bottom", "size_pts", "native_top", "native_bottom",
            "touch_time_ny", "touch_session", "touch_price", "trading_days_to_touch"]
    per_fvg = touches[touches.touched][keep].merge(wide.reset_index(), on="fvg_id")
    per_fvg.to_csv(out_dir / "fvgs.csv", index=False)
    per_fvg.to_parquet(out_dir / "fvgs.parquet", index=False)

    tables = summarize(win, thr)
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("# NQ daily FVG price reaction after first tap (study 1.2)\n\n")
        f.write(f"{int(touches.touched.sum())} tapped daily FVGs, {raw.index[0].date()} to {raw.index[-1].date()}.\n\n")
        f.write(DEFINITIONS)
        f.write("Session-level rows are in the CSV files; this page shows all / bullish / bearish.\n\n")
        for name, t in tables.items():
            t.to_csv(out_dir / f"summary_{name}.csv", index=False)
            f.write(f"## {name}\n\n{_md(t[t.session == 'all'])}\n\n")
    return {"touches": touches, "win": win, "thr": thr, "tables": tables}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 50)
    for k, v in res["tables"].items():
        print(f"\n== {k} ==")
        print(v[(v.session == "all")].to_string(index=False))
