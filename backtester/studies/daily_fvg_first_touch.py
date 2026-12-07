"""Study 1.1: first touch of newly formed Daily Fair Value Gaps (NQ).

Pipeline
1. Load unadjusted 1-minute NQ.v.0 bars and additively back-adjust them at each
   contract roll (see backtester.data.rolls.back_adjust). Without this, the
   ~200-300 point roll jump would create fake daily gaps and fake touches.
2. Build daily candles on the CME trading day: 18:00 New York to 17:00 New York
   (the Sunday evening session belongs to Monday). The first trading day in the
   file is dropped because it starts mid-session.
3. Detect daily FVGs. Candle 3 must have CLOSED before the gap exists, so
   scanning for touches starts at the first 1-minute bar of the next trading day.
     Bullish: low(c3) > high(c1); gap = [high(c1), low(c3)]
     Bearish: high(c3) < low(c1); gap = [high(c3), low(c1)]
4. Walk forward on 1-minute bars and record the first bar that trades into the
   gap (bullish: low <= top; bearish: high >= bottom), the session it happened
   in, and what price did for the rest of that trading day.

Nothing after a bar is used to describe that bar's event except the explicitly
"rest of touch day" columns, which are outcome measurements, not signals.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import NY, trading_day

# Session buckets (New York time, [start, end)). Together they cover the whole
# 18:00-17:00 futures day with no gaps or overlaps.
SESSIONS = [
    ("asia", 18 * 60, 24 * 60),          # 18:00-00:00
    ("london", 0, 7 * 60),               # 00:00-07:00 (incl. London open 02:00-05:00)
    ("ny_premarket", 7 * 60, 9 * 60 + 30),   # 07:00-09:30 (8:30 news)
    ("ny_am", 9 * 60 + 30, 12 * 60),     # 09:30-12:00
    ("ny_lunch", 12 * 60, 13 * 60 + 30), # 12:00-13:30
    ("ny_pm", 13 * 60 + 30, 17 * 60),    # 13:30-17:00
]
SESSION_ORDER = [s[0] for s in SESSIONS]


def session_of(minute_of_day: int) -> str:
    for name, s, e in SESSIONS:
        if s <= minute_of_day < e:
            return name
    return "closed"  # 17:00-18:00 maintenance break (should not happen)


def build_daily(adj: pd.DataFrame) -> pd.DataFrame:
    day = trading_day(adj.index)
    g = adj.assign(day=day.values, i=np.arange(len(adj))).groupby("day")
    daily = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                  close=("close", "last"), volume=("volume", "sum"),
                  first_i=("i", "first"), last_i=("i", "last"), n_bars=("i", "size"))
    daily = daily.iloc[1:]  # first day in the file starts mid-session
    return daily


def detect_daily_fvgs(daily: pd.DataFrame) -> pd.DataFrame:
    h, l = daily["high"].to_numpy(), daily["low"].to_numpy()
    days = daily.index
    rows = []
    for k in range(2, len(daily)):
        c1, c3 = k - 2, k
        if l[c3] > h[c1]:
            rows.append(("bullish", h[c1], l[c3], k))
        elif h[c3] < l[c1]:
            rows.append(("bearish", h[c3], l[c1], k))
    out = []
    for direction, bottom, top, k in rows:
        out.append({
            "direction": direction,
            "c1_date": days[k - 2].date(), "c2_date": days[k - 1].date(), "c3_date": days[k].date(),
            "formation_date": days[k].date(),
            "top": top, "bottom": bottom, "ce": (top + bottom) / 2, "size_pts": top - bottom,
            "k_idx": k,
        })
    return pd.DataFrame(out)


def first_touch(raw: pd.DataFrame, adj: pd.DataFrame, offset: pd.Series,
                daily: pd.DataFrame, fvgs: pd.DataFrame) -> pd.DataFrame:
    o, h, l, c = (adj[x].to_numpy() for x in ("open", "high", "low", "close"))
    off = offset.to_numpy()
    idx_utc = adj.index
    ny = idx_utc.tz_convert(NY)
    mod = np.asarray(ny.hour * 60 + ny.minute)
    tday = trading_day(idx_utc)
    day_first_i = daily["first_i"].to_numpy()
    day_last_i = daily["last_i"].to_numpy()
    day_close = daily["close"].to_numpy()
    n_days = len(daily)
    n = len(adj)
    small_day = daily["n_bars"].to_numpy() < 1000  # holiday / early-close sessions
    # per-bar session id; a new "block" starts whenever the session or trading day changes
    sess_id = np.full(n, -1)
    for j, (_, s0, e0) in enumerate(SESSIONS):
        sess_id[(mod >= s0) & (mod < e0)] = j
    block = np.r_[0, np.cumsum((sess_id[1:] != sess_id[:-1]) | (tday[1:] != tday[:-1]))]
    block_end = np.r_[np.flatnonzero(np.diff(block)), n - 1][block]  # last bar index of each bar's block

    recs = []
    for r in fvgs.itertuples(index=False):
        k = r.k_idx
        top, bot, ce, size = r.top, r.bottom, r.ce, r.size_pts
        bull = r.direction == "bullish"
        native_off = off[day_last_i[k]]  # contract in force when candle 3 closed
        rec = {
            "native_top": top - native_off, "native_bottom": bot - native_off,
            "native_ce": ce - native_off, "adj_offset": native_off,
            "contract_instrument_id": int(raw["instrument_id"].iat[day_last_i[k]]),
            "c3_close": day_close[k],
            "c2_range_pts": daily["high"].iat[k - 1] - daily["low"].iat[k - 1],
            "short_session_in_pattern": bool(small_day[k - 2:k + 1].any()),
        }
        start = day_last_i[k] + 1 if k + 1 < n_days else n
        if start >= n:
            recs.append({**rec, "touched": False})
            continue
        rec["confirmed_at_utc"] = idx_utc[start - 1] + pd.Timedelta(minutes=1)
        if bull:
            hit = l[start:] <= top
            far = l[start:] <= bot
        else:
            hit = h[start:] >= bot
            far = h[start:] >= top
        # first full fill (price reaches the far edge), any time after formation
        if far.any():
            fi = start + int(np.argmax(far))
            rec["full_fill_time_utc"] = idx_utc[fi]
            rec["full_fill_trading_days"] = int(np.searchsorted(day_first_i, fi, side="right") - 1 - k)
        if not hit.any():
            rec["touched"] = False
            rec["censored_at_utc"] = idx_utc[-1]
            recs.append(rec)
            continue
        ti = start + int(np.argmax(hit))
        td_k = int(np.searchsorted(day_first_i, ti, side="right") - 1)  # daily row of touch
        day_end = day_last_i[td_k]
        seg = slice(ti, day_end + 1)
        is_day_open_bar = ti == day_first_i[td_k]
        # where the touch bar opened relative to the gap
        if bull:
            open_pos = "outside" if o[ti] > top else ("inside" if o[ti] >= bot else "through")
        else:
            open_pos = "outside" if o[ti] < bot else ("inside" if o[ti] <= top else "through")
        if bull:
            touch_price = min(o[ti], top)
            worst = l[seg].min()
            pen = (top - worst) / size if size > 0 else np.nan
            reached_ce = worst <= ce
            full = worst <= bot
            mfe = h[seg].max() - top
            drawdown = top - worst
            cl = day_close[td_k]
            close_pos = "beyond_far_edge" if cl < bot else ("inside" if cl <= top else "outside_respected")
            # first-bar order: did CE come before a new high of the day after touch?
            ce_hit = np.flatnonzero(l[seg] <= ce)
            ff_hit = np.flatnonzero(l[seg] <= bot)
        else:
            touch_price = max(o[ti], bot)
            worst = h[seg].max()
            pen = (worst - bot) / size if size > 0 else np.nan
            reached_ce = worst >= ce
            full = worst >= top
            mfe = bot - l[seg].min()
            drawdown = worst - bot
            cl = day_close[td_k]
            close_pos = "beyond_far_edge" if cl > top else ("inside" if cl >= bot else "outside_respected")
            ce_hit = np.flatnonzero(h[seg] >= ce)
            ff_hit = np.flatnonzero(h[seg] >= top)
        sseg = slice(ti, block_end[ti] + 1)  # touch bar to end of the session it happened in
        if bull:
            s_worst = l[sseg].min()
            s_pen_pts = top - s_worst
        else:
            s_worst = h[sseg].max()
            s_pen_pts = s_worst - bot
        pen_pts = pen * size
        t_ny = ny[ti]
        rec.update({
            "touched": True,
            "touch_time_utc": idx_utc[ti],
            "touch_time_ny": t_ny.tz_localize(None),
            "touch_trading_date": tday[ti].date(),
            "touch_weekday": tday[ti].day_name(),
            "touch_session": session_of(int(mod[ti])),
            "trading_days_to_touch": td_k - k,   # 1 = the very next day
            "hours_to_touch": (idx_utc[ti] - rec["confirmed_at_utc"]).total_seconds() / 3600,
            "touch_on_day_open_bar": bool(is_day_open_bar),
            "touch_bar_open_vs_gap": open_pos,
            "touch_price": touch_price,
            "calendar_days_to_touch": (idx_utc[ti] - rec["confirmed_at_utc"]).total_seconds() / 86400,
            "touchday_max_penetration_pts": pen_pts,
            "touchday_max_penetration_pct": pen * 100,
            "touchday_invalidated_close": bool(close_pos == "beyond_far_edge"),
            "session_max_penetration_pts": s_pen_pts,
            "session_max_penetration_pct": s_pen_pts / size * 100 if size > 0 else np.nan,
            "touchday_reached_ce": bool(reached_ce),
            "touchday_full_fill": bool(full),
            "touchday_minutes_to_ce": int(ce_hit[0]) if len(ce_hit) else np.nan,
            "touchday_minutes_to_full_fill": int(ff_hit[0]) if len(ff_hit) else np.nan,
            "touchday_mfe_from_near_edge_pts": mfe,
            "touchday_drawdown_from_near_edge_pts": drawdown,
            "touchday_close": cl,
            "touchday_close_vs_gap": close_pos,
            "touch_crosses_roll": bool(raw["instrument_id"].iat[ti] != rec["contract_instrument_id"]),
        })
        recs.append(rec)
    out = pd.concat([fvgs.drop(columns="k_idx").reset_index(drop=True), pd.DataFrame(recs)], axis=1)
    return out


def _md(t: pd.DataFrame) -> str:
    cols = [str(c) for c in t.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in t.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


def _pct(x) -> float:
    x = pd.Series(x).dropna()
    return round(100 * x.mean(), 1) if len(x) else np.nan


def summarize(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    t = df[df["touched"]]
    out = {}

    def block(g: pd.DataFrame, gt: pd.DataFrame) -> dict:
        return {
            "fvgs": len(g),
            "touched": len(gt),
            "touched_pct": _pct(g["touched"]),
            "median_size_pts": round(g["size_pts"].median(), 2),
            "touch_next_day_pct": _pct(g["trading_days_to_touch"].eq(1).where(g["touched"], False)),
            "touch_within_5d_pct": _pct(g["trading_days_to_touch"].le(5).where(g["touched"], False)),
            "touch_within_20d_pct": _pct(g["trading_days_to_touch"].le(20).where(g["touched"], False)),
            "median_days_to_touch": gt["trading_days_to_touch"].median(),
            "touch_on_day_open_pct": _pct(gt["touch_on_day_open_bar"]),
            "touchday_ce_pct": _pct(gt["touchday_reached_ce"]),
            "touchday_full_fill_pct": _pct(gt["touchday_full_fill"]),
            "touchday_close_respected_pct": _pct(gt["touchday_close_vs_gap"].eq("outside_respected")),
            "touchday_close_inside_pct": _pct(gt["touchday_close_vs_gap"].eq("inside")),
            "touchday_close_through_pct": _pct(gt["touchday_close_vs_gap"].eq("beyond_far_edge")),
            "median_penetration_pct": round(gt["touchday_max_penetration_pct"].median(), 1) if len(gt) else np.nan,
            "median_mfe_pts": round(gt["touchday_mfe_from_near_edge_pts"].median(), 2) if len(gt) else np.nan,
            "median_drawdown_pts": round(gt["touchday_drawdown_from_near_edge_pts"].median(), 2) if len(gt) else np.nan,
        }

    rows = [{"direction": "all", **block(df, t)}]
    for d in ("bullish", "bearish"):
        rows.append({"direction": d, **block(df[df.direction == d], t[t.direction == d])})
    out["overall"] = pd.DataFrame(rows)

    # by session of first touch (touched gaps only)
    rows = []
    for d in ("all", "bullish", "bearish"):
        td = t if d == "all" else t[t.direction == d]
        for s in SESSION_ORDER:
            g = td[td.touch_session == s]
            rows.append({
                "direction": d, "session": s, "touches": len(g),
                "share_of_touches_pct": round(100 * len(g) / len(td), 1) if len(td) else np.nan,
                "on_day_open_bar_pct": _pct(g["touch_on_day_open_bar"]),
                "touchday_ce_pct": _pct(g["touchday_reached_ce"]),
                "touchday_full_fill_pct": _pct(g["touchday_full_fill"]),
                "touchday_close_respected_pct": _pct(g["touchday_close_vs_gap"].eq("outside_respected")),
                "touchday_close_through_pct": _pct(g["touchday_close_vs_gap"].eq("beyond_far_edge")),
                "median_penetration_pct": round(g["touchday_max_penetration_pct"].median(), 1) if len(g) else np.nan,
                "median_mfe_pts": round(g["touchday_mfe_from_near_edge_pts"].median(), 2) if len(g) else np.nan,
                "median_drawdown_pts": round(g["touchday_drawdown_from_near_edge_pts"].median(), 2) if len(g) else np.nan,
            })
    out["by_session"] = pd.DataFrame(rows)

    # days-to-touch distribution
    bins = [0, 1, 2, 3, 5, 10, 20, 60, 10**6]
    labels = ["1", "2", "3", "4-5", "6-10", "11-20", "21-60", ">60"]
    rows = []
    for d in ("all", "bullish", "bearish"):
        g = df if d == "all" else df[df.direction == d]
        cut = pd.cut(g.loc[g.touched, "trading_days_to_touch"], bins=bins, labels=labels)
        vc = cut.value_counts().reindex(labels, fill_value=0)
        row = {"direction": d, **{f"days_{k}": int(v) for k, v in vc.items()}, "never_touched": int((~g.touched).sum())}
        rows.append(row)
    out["days_to_touch"] = pd.DataFrame(rows)

    # by year of formation (stability check)
    df2 = df.assign(year=pd.to_datetime(df["formation_date"]).dt.year)
    rows = []
    for (y, d), g in df2.groupby(["year", "direction"]):
        gt = g[g.touched]
        rows.append({"year": y, "direction": d, "fvgs": len(g), "touched_pct": _pct(g.touched),
                     "median_days_to_touch": gt["trading_days_to_touch"].median(),
                     "touchday_close_respected_pct": _pct(gt["touchday_close_vs_gap"].eq("outside_respected")),
                     "touchday_full_fill_pct": _pct(gt["touchday_full_fill"])})
    out["by_year"] = pd.DataFrame(rows)

    # 1.1 penetration stats, for two windows: rest of touch day and rest of touch session
    def pen_block(g: pd.DataFrame, win: str) -> dict:
        raw_pts, pct = g[f"{win}_max_penetration_pts"], g[f"{win}_max_penetration_pct"]
        pts = np.minimum(raw_pts, g["size_pts"])      # depth INTO the gap, capped at its size
        pct_in = pct.clip(upper=100)                    # 0-100%
        over = (raw_pts - g["size_pts"]).clip(lower=0)  # points beyond the far edge
        d = {"n_touched": len(g)}
        for name, x in (("pts", pts), ("pct", pct_in)):
            d.update({f"avg_{name}": round(x.mean(), 1), f"median_{name}": round(x.median(), 1),
                      f"min_{name}": round(x.min(), 1), f"max_{name}": round(x.max(), 1)})
        thr = over[pct > 100 + 1e-9]
        d["avg_pts_beyond_far_edge_when_through"] = round(thr.mean(), 1) if len(thr) else np.nan
        d["median_pts_beyond_far_edge_when_through"] = round(thr.median(), 1) if len(thr) else np.nan
        for lvl in (25, 50, 75, 100):
            d[f"reached_{lvl}pct"] = _pct(pct >= lvl - 1e-9)
        d["completely_penetrated_pct"] = _pct(pct > 100 + 1e-9)  # traded beyond the far edge
        if win == "touchday":
            d["invalidated_daily_close_pct"] = _pct(g["touchday_invalidated_close"])
        return d

    rows = []
    for win in ("touchday", "session"):
        for d in ("all", "bullish", "bearish"):
            g = t if d == "all" else t[t.direction == d]
            rows.append({"window": win, "direction": d, "session": "all", **pen_block(g, win)})
            for s in SESSION_ORDER:
                gs = g[g.touch_session == s]
                if len(gs):
                    rows.append({"window": win, "direction": d, "session": s, **pen_block(gs, win)})
    out["penetration"] = pd.DataFrame(rows)

    # time from confirmation (candle 3 close) to first touch
    rows = []
    for d in ("all", "bullish", "bearish"):
        g = t if d == "all" else t[t.direction == d]
        for col in ("trading_days_to_touch", "calendar_days_to_touch", "hours_to_touch"):
            x = g[col]
            rows.append({"direction": d, "measure": col, "avg": round(x.mean(), 1), "median": round(x.median(), 1),
                         "min": round(x.min(), 2), "max": round(x.max(), 1)})
    out["time_to_touch"] = pd.DataFrame(rows)
    return out


DEFINITIONS = """## Definitions

- Daily candle: CME trading day, 18:00 to 17:00 New York (Sunday evening belongs to Monday).
- Prices are back-adjusted at each quarterly roll (jump = new contract's first open minus old
  contract's last close, one minute apart at 00:00 UTC). `native_*` columns give the levels in the
  contract that was front month when candle 3 closed. Without adjustment, 9 fake bullish gaps
  appeared on roll days and 2 real bearish gaps were missed.
- An FVG exists only once candle 3 has closed; the touch search starts at the next day's first bar.
- First touch: first 1-minute bar that trades into the gap (bullish: low <= top, bearish: high >= bottom).
- Sessions (New York, by bar open): asia 18:00-00:00, london 00:00-07:00, ny_premarket 07:00-09:30,
  ny_am 09:30-12:00, ny_lunch 12:00-13:30, ny_pm 13:30-17:00.
- trading_days_to_touch: 1 = the trading day right after candle 3.
- Touch-day columns look at the touch bar through the end of that trading day:
  penetration % = deepest move into the gap as % of its size (100 = far edge, >100 = through it);
  full fill = reached the far edge; close respected / inside / through = where that day closed.
  MFE = furthest move away from the gap measured from the near edge, drawdown = furthest move into/through
  it from the near edge. They are the day's extremes after the touch and are NOT ordered in time,
  so they are descriptive only, not a trade result.
- Penetration (section 1.1) is measured in two windows from the first-touch bar: to the end of the
  touch day (primary) and to the end of the session the touch happened in. Points = deepest price
  inside/through the gap minus the near edge. % = points / gap size; >100% means it went past the far
  edge. In the summary tables pts/% are capped at the gap size (depth INTO the gap); the overshoot past
  the far edge is reported separately. The per-FVG file keeps the uncapped numbers. Mitigation levels (25/50/75/100%) and penetration stats are over touched gaps only.
- Completely penetrated = traded beyond the far edge. Invalidated = the touch day CLOSED beyond the
  far edge.
- Time to touch is measured from candle 3's close (17:00 New York) to the first-touch bar.
- No commissions or slippage apply here: this is a descriptive study, not a trade test.

"""


def run(data_dir: str | Path = "data/raw/NQ.v.0_ohlcv-1m", out_dir: str | Path = "results/nq_daily_fvg/1.1a_first_tap_day") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    fvgs = detect_daily_fvgs(daily)
    df = first_touch(raw, adj, offset, daily, fvgs)
    df.insert(0, "fvg_id", np.arange(1, len(df) + 1))
    df.to_csv(out_dir / "fvgs.csv", index=False)
    df.to_parquet(out_dir / "fvgs.parquet", index=False)
    daily.drop(columns=["first_i", "last_i"]).to_csv(out_dir / "daily_candles_backadjusted.csv")
    tables = summarize(df)
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("# NQ daily FVG first-touch study (1.1)\n\n")
        f.write(f"Data: {raw.index[0]} to {raw.index[-1]} UTC, {len(raw):,} 1-minute bars, "
                f"{len(daily)} trading days (18:00-17:00 New York).\n\n")
        f.write(DEFINITIONS)
        for name, t in tables.items():
            t.to_csv(out_dir / f"summary_{name}.csv", index=False)
            f.write(f"## {name}\n\n{_md(t)}\n\n")
    return {"raw": raw, "daily": daily, "fvgs": df, "tables": tables}


if __name__ == "__main__":
    res = run()
    for k, v in res["tables"].items():
        print(f"\n== {k} ==")
        print(v.to_string(index=False))
