"""NY AM liquidity sweep -> target the other side's liquidity.

One trade per day at most, NQ and ES separately, 1-minute data, 5 years, flat by 4 PM ET.

Liquidity ("levels"), all from back-adjusted 1m data, New York time candles (4h: 18,22,02,06,10,14):
- swing highs / lows on 15m, 1h and 4h candles (higher/lower than the 2 candles each side; usable only once those
  2 later candles have closed). A level stays "live" until price trades through it, for up to 5 trading days.
- gaps: 1h and 4h fair value gaps. A bearish gap above price = sell-side target for buyers above... we use its
  BOTTOM as the level for a short (price runs up into the gap), a bullish gap's TOP for a long.
Sweep = between 9:30 and 12:00 ET, a 1m candle trades through a live level. Taking a HIGH (or running up into a
bearish gap) -> we look to SHORT; taking a LOW -> LONG. If several levels go on one candle, the biggest timeframe
names it. We walk the day's sweeps in time order and take the first one that gives an entry.

Entries:
- "at_sweep":   limit order at the level, filled the moment it is taken (a fixed / ATR stop only, since the sweep
                extreme is not known yet). Stop is checked on the fill candle, target is not.
- "close_back": a 1m candle closes back on the other side of the level within 15 minutes -> market at next open.
- "ifvg":       within 60 minutes, the first 1m gap of the run into the sweep (formed from 30 min before the sweep)
                is closed through against the run -> market at next open (the user's IFVG entry).
Stops (one each, compared):
- "extreme+X": beyond the sweep's extreme (highest high from the sweep to the entry for a short) + X points.
- "fixed X":   X points from entry.
- "atr X":     X * 14-day average daily range from entry.
Targets: "opp_nearest" = nearest live opposite swing (15m/1h/4h) beyond entry; "opp_1h4h" = nearest live opposite
1h or 4h swing; "1R", "2R".
Fills: market entries and stops 1 tick worse; target needs 1 tick through; stop+target in the same 1m candle = stop;
still open at 3:59 PM -> closed at that close. R = points / risk points. $ per micro after $0.62/side placeholder.

Run:  python -m backtester.studies.ny_am_sweep  -> results/ny_am_sweep/
      python -m backtester.studies.ny_am_sweep big_only  -> results/ny_am_sweep/sweeps_1h_4h_only/ (15m sweeps ignored)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import to_ny, trading_day
from backtester.studies.daily_fvg_first_touch import _md, build_daily

MARKETS = {"NQ": ("data/raw/NQ.v.0_ohlcv-1m", 0.25, 2.0), "ES": ("data/raw/ES.v.0_ohlcv-1m", 0.25, 5.0)}
COMM = 0.62
OPEN, SIG_END, FLAT = 9 * 60 + 30, 12 * 60, 16 * 60
LIFE = 5 * 1380   # ~5 trading days of 1m bars
TF_RANK = {"15m": 1, "1h": 2, "gap_1h": 2, "4h": 3, "gap_4h": 3}
# points for NQ; ES uses a quarter (ES moves ~1/4 of NQ in points)
EXT_BUF = (0, 5, 10, 20, 40)
FIXED = (20, 40, 60, 100, 150)
ATRS = (0.1, 0.2, 0.3)
TARGETS = ("opp_nearest", "opp_1h4h", "1R", "2R")


def htf(adj, ny, rule):
    """HTF candles: arrays of (high, low, first 1m idx, last 1m idx)."""
    off = "2h" if rule == "4h" else None
    pos = pd.Series(np.arange(len(adj)), index=ny)
    df = pd.DataFrame({"h": adj.high.to_numpy(), "l": adj.low.to_numpy(), "i": np.arange(len(adj))}, index=ny)
    g = df.resample(rule, offset=off).agg({"h": "max", "l": "min", "i": ["first", "last"]}).dropna()
    return g[("h", "max")].to_numpy(), g[("l", "min")].to_numpy(), g[("i", "first")].to_numpy(int), g[("i", "last")].to_numpy(int)


def first_through(arr, start, level, up):
    """First 1m index >= start (within LIFE) where high > level (up) or low < level."""
    seg = arr[start:start + LIFE]
    hit = np.flatnonzero(seg > level) if up else np.flatnonzero(seg < level)
    return start + hit[0] if hit.size else -1


def build_levels(adj, ny, H, L):
    """Rows: kind (tf), side ('high' -> short on sweep, 'low' -> long), price, live_from idx, taken idx (-1 none),
    expires idx."""
    rows = []
    for tf, rule in (("15m", "15min"), ("1h", "1h"), ("4h", "4h")):
        h, l, fi, la = htf(adj, ny, rule)
        n = len(h)
        for i in range(2, n - 2):
            for side, arr, up in (("high", h, True), ("low", l, False)):
                w = arr[i - 2:i + 3]
                if (up and arr[i] < w.max()) or (not up and arr[i] > w.min()):
                    continue
                conf = la[i + 2] + 1
                t = first_through(H if up else L, la[i] + 1, arr[i], up)
                if t != -1 and t < conf:
                    continue  # taken before it was a confirmed swing
                rows.append((tf, side, arr[i], conf, t, la[i] + LIFE))
        if tf in ("1h", "4h"):
            for i in range(2, n):
                if h[i] < l[i - 2]:      # bearish gap above -> level = bottom, short when price runs up into it
                    lv, side, up = h[i], "high", True
                elif l[i] > h[i - 2]:    # bullish gap below -> level = top, long when price drops into it
                    lv, side, up = l[i], "low", False
                else:
                    continue
                conf = la[i] + 1
                seg = (H if up else L)[conf:conf + LIFE]
                hit = np.flatnonzero(seg >= lv) if up else np.flatnonzero(seg <= lv)
                t = conf + hit[0] if hit.size else -1
                rows.append(("gap_" + tf, side, lv, conf, t, la[i] + LIFE))
    return pd.DataFrame(rows, columns=["tf", "side", "price", "live_from", "taken", "expires"])


def simulate(d, entry, stop, target, s_idx, end, H, L, O, C, tick, check_target_first_bar=True):
    """d=+1 long / -1 short. Returns (result, exit price, exit idx, drawdown pts)."""
    hh, ll = H[s_idx:end + 1], L[s_idx:end + 1]
    if d == 1:
        s_hit = np.flatnonzero(ll <= stop)
        t_hit = np.flatnonzero(hh >= target + tick)
    else:
        s_hit = np.flatnonzero(hh >= stop)
        t_hit = np.flatnonzero(ll <= target - tick)
    if not check_target_first_bar:
        t_hit = t_hit[t_hit > 0]
    si = s_hit[0] if s_hit.size else 10 ** 9
    ti = t_hit[0] if t_hit.size else 10 ** 9
    if si <= ti and si < 10 ** 9:
        q = s_idx + si
        px = (min(O[q], stop) - tick if d == 1 else max(O[q], stop) + tick) if si > 0 else stop - d * tick
        res = "stop"
    elif ti < 10 ** 9:
        q, px, res = s_idx + ti, target, "target"
    else:
        q, px, res = end, C[end], "time"
    adverse = (entry - L[s_idx:q + 1].min()) if d == 1 else (H[s_idx:q + 1].max() - entry)
    return res, px, q, adverse


def run_market(name, path, tick, pt, skip_15m=False):
    raw = load_bars(path)
    adj, _ = back_adjust(raw)
    O, H, L, C = (adj[x].to_numpy() for x in ("open", "high", "low", "close"))
    ny = to_ny(adj.index)
    mins = np.asarray(ny.hour * 60 + ny.minute)
    td = np.asarray(trading_day(adj.index))
    daily = build_daily(adj)
    rng = (daily.high - daily.low).rolling(14).mean().shift(1)
    atr_by_day = dict(zip(daily.index.values, rng.to_numpy()))
    lv = build_levels(adj, ny, H, L)
    lv.to_csv(Path("results/ny_am_sweep") / f"levels_{name}.csv", index=False)  # all levels, incl. 15m
    scale = 1.0 if name == "NQ" else 0.25
    swing = lv[lv.tf.isin(["15m", "1h", "4h"])]
    sw = {s: swing[swing.side == s] for s in ("high", "low")}
    # sweeps in the NY AM window
    tk = lv[lv.taken >= 0].copy()
    tk = tk[(tk.taken < tk.expires)]
    if skip_15m:
        tk = tk[tk.tf != "15m"]
    tk["min"] = mins[tk.taken.to_numpy()]
    tk = tk[(tk["min"] >= OPEN) & (tk["min"] < SIG_END)]
    tk["day"] = td[tk.taken.to_numpy()]
    tk["rank"] = tk.tf.map(TF_RANK)
    starts = np.flatnonzero(np.r_[True, td[1:] != td[:-1]])
    ends = np.r_[starts[1:], len(td)] - 1
    day_end = {}
    for a, b in zip(starts, ends):
        k = np.flatnonzero((mins[a:b + 1] >= OPEN) & (mins[a:b + 1] < FLAT))
        if k.size:
            day_end[td[a]] = a + k[-1]
    rows = []
    for day, g in tk.groupby("day"):
        end = day_end.get(day)
        if end is None:
            continue
        atr = atr_by_day.get(day, np.nan)
        # one event per (candle, side): biggest timeframe, most extreme level
        ev = g.sort_values(["taken", "rank"], ascending=[True, False]).drop_duplicates(["taken", "side"])
        done = set()
        for e in ev.itertuples(index=False):
            d = -1 if e.side == "high" else 1
            s = e.taken
            for entry_type in ("at_sweep", "close_back", "ifvg"):
                if entry_type in done:
                    continue
                if entry_type == "at_sweep":
                    ei, entry = s, e.price + d * 0  # limit at the level
                    if d == -1:
                        entry = max(e.price, O[s])  # gapped through -> filled at the open (better for us)
                    else:
                        entry = min(e.price, O[s])
                    first_check = s
                elif entry_type == "close_back":
                    w = C[s:min(s + 15, end) + 1]
                    hit = np.flatnonzero(w < e.price) if d == -1 else np.flatnonzero(w > e.price)
                    if not hit.size or s + hit[0] + 1 > end:
                        continue
                    ei = s + hit[0] + 1
                    entry, first_check = O[ei] + d * tick, ei
                else:
                    sig = None
                    lim = min(s + 60, end)
                    for k in range(max(s - 30, 2), lim + 1):
                        if d == -1 and L[k] > H[k - 2]:
                            bot = H[k - 2]
                            hit = np.flatnonzero(C[max(k + 1, s):lim + 1] < bot)
                        elif d == 1 and H[k] < L[k - 2]:
                            top = L[k - 2]
                            hit = np.flatnonzero(C[max(k + 1, s):lim + 1] > top)
                        else:
                            continue
                        if hit.size:
                            j = max(k + 1, s) + hit[0]
                            sig = j if sig is None else min(sig, j)
                    if sig is None or sig + 1 > end:
                        continue
                    ei = sig + 1
                    entry, first_check = O[ei] + d * tick, ei
                done.add(entry_type)
                ext = (H[s:ei].max() if ei > s else H[s]) if d == -1 else (L[s:ei].min() if ei > s else L[s])
                stops = {}
                if entry_type != "at_sweep":
                    for b in EXT_BUF:
                        stops[f"extreme+{b}"] = ext - d * b * scale
                for f in FIXED:
                    stops[f"fixed {f}"] = entry - d * f * scale
                if np.isfinite(atr):
                    for a in ATRS:
                        stops[f"atr {a}"] = entry - d * a * atr
                # opposite liquidity live at entry
                opp = sw["low" if d == -1 else "high"]
                live = opp[(opp.live_from <= ei) & ((opp.taken < 0) | (opp.taken > ei)) & (opp.expires > ei)]
                live = live[(live.price < entry) if d == -1 else (live.price > entry)]
                tg = {}
                for tn, sub in (("opp_nearest", live), ("opp_1h4h", live[live.tf.isin(["1h", "4h"])])):
                    tg[tn] = (sub.price.max() if d == -1 else sub.price.min()) if len(sub) else None
                base = {"market": name, "day": pd.Timestamp(day), "entry_type": entry_type, "swept": e.tf,
                        "direction": "long" if d == 1 else "short", "sweep_time": ny[s].strftime("%H:%M"),
                        "entry_time": ny[ei].strftime("%H:%M"), "entry": entry, "level": e.price}
                for sn, stop in stops.items():
                    risk = d * (entry - stop)
                    if risk <= tick:
                        continue
                    for tn in TARGETS:
                        target = entry + d * risk * (1 if tn == "1R" else 2) if tn in ("1R", "2R") else tg[tn]
                        if target is None:
                            continue
                        res, px, q, dd = simulate(d, entry, stop, target, first_check, end, H, L, O, C, tick,
                                                  check_target_first_bar=entry_type != "at_sweep")
                        pnl = d * (px - entry)
                        rows.append({**base, "stop": sn, "target": tn, "stop_px": stop, "target_px": target,
                                     "risk_pts": risk, "target_pts": d * (target - entry), "result": res,
                                     "exit_time": ny[q].strftime("%H:%M"), "pnl_pts": pnl, "r": pnl / risk,
                                     "drawdown_pts": min(dd, risk + tick), "usd_per_micro": pnl * pt - 2 * COMM})
            if len(done) == 3:
                break
    return pd.DataFrame(rows)


def streak(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def stats(t, months):
    return {"trades": len(t), "trades_per_month": round(len(t) / months, 1),
            "win_rate_pct": round(100 * (t.result == "target").mean(), 1),
            "green_pct": round(100 * (t.pnl_pts > 0).mean(), 1),
            "avg_r": round(t.r.mean(), 3), "total_r": round(t.r.sum(), 1),
            "median_risk_pts": round(t.risk_pts.median(), 2), "median_target_pts": round(t.target_pts.median(), 2),
            "longest_losing_streak": streak((t.pnl_pts <= 0).tolist()),
            "usd_per_micro_per_month": round(t.usd_per_micro.sum() / months, 0)}


def run(out_dir=Path("results/ny_am_sweep"), skip_15m=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    T = pd.concat([run_market(m, *v, skip_15m=skip_15m) for m, v in MARKETS.items()], ignore_index=True)
    T.to_parquet(out / "all_trades.parquet", index=False)
    T["period"] = np.where(T.day.dt.year <= 2024, "2021-24", "2025-26")
    m_all = (T.day.max() - T.day.min()).days / 30.44
    m_p = {p: (g.day.max() - g.day.min()).days / 30.44 for p, g in T.groupby("period")}
    keys = ["market", "entry_type", "stop", "target"]
    rows = []
    for k, g in T.groupby(keys, sort=False):
        r = dict(zip(keys, k)) | stats(g, m_all)
        for p in ("2021-24", "2025-26"):
            gp = g[g.period == p]
            r[f"avg_r_{p}"] = round(gp.r.mean(), 3) if len(gp) else np.nan
            r[f"win_rate_{p}"] = round(100 * (gp.result == "target").mean(), 1) if len(gp) else np.nan
        yr = g.groupby(g.day.dt.year).r.sum()
        r["years_positive"] = f"{int((yr > 0).sum())}/{len(yr)}"
        rows.append(r)
    G = pd.DataFrame(rows)
    G.to_csv(out / "grid_all.csv", index=False)
    # pick on 2021-24 only: best avg R per market/entry with 100+ trades, then show 2025-26
    picks = (G[G.trades >= 100].sort_values("avg_r_2021-24", ascending=False)
             .groupby(["market", "entry_type"]).head(3))
    picks.to_csv(out / "picked_on_2021_24.csv", index=False)
    hw = (G[(G.trades >= 100) & (G["avg_r_2021-24"] > 0)].sort_values("win_rate_2021-24", ascending=False)
          .groupby(["market", "entry_type"]).head(3))
    hw.to_csv(out / "highest_win_rate_positive.csv", index=False)
    # by what got swept, for each market's overall pick
    best = picks.groupby("market").head(1)
    sub = T.merge(best[keys], on=keys)
    S = sub.groupby(["market", "entry_type", "stop", "target", "swept"]).apply(
        lambda g: pd.Series(stats(g, m_all))).reset_index()
    S.to_csv(out / "best_by_swept_level.csv", index=False)
    Y = sub.groupby(["market", sub.day.dt.year.rename("year")]).apply(
        lambda g: pd.Series({"trades": len(g), "win_rate_pct": round(100 * (g.result == "target").mean(), 1),
                             "avg_r": round(g.r.mean(), 3), "total_r": round(g.r.sum(), 1)})).reset_index()
    Y.to_csv(out / "best_by_year.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# NY AM liquidity sweep\n\n```\n" + __doc__ + "```\n\n## Picked on 2021-24 (top 3 per entry)\n\n"
                 + _md(picks) + "\n\n## Highest win rate that still made money in 2021-24\n\n" + _md(hw)
                 + "\n\n## Best pick by swept level\n\n" + _md(S) + "\n\n## Best pick by year\n\n" + _md(Y) + "\n")
    return {"G": G, "picks": picks, "hw": hw, "S": S, "Y": Y}


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    import sys
    big = "big_only" in sys.argv  # only 1h/4h swings and 1h/4h gaps count as a sweep (15m ignored)
    r = run(Path("results/ny_am_sweep/sweeps_1h_4h_only") if big else Path("results/ny_am_sweep"), skip_15m=big)
    cols = ["market", "entry_type", "stop", "target", "trades", "trades_per_month", "win_rate_pct", "avg_r",
            "avg_r_2021-24", "avg_r_2025-26", "win_rate_2021-24", "win_rate_2025-26", "median_risk_pts",
            "longest_losing_streak", "usd_per_micro_per_month", "years_positive"]
    print(r["picks"][cols].to_string(index=False))
    print(r["hw"][cols].to_string(index=False))
    print(r["S"].to_string(index=False))
    print(r["Y"].to_string(index=False))
