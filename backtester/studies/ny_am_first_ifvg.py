"""First 1-minute IFVG of the NY AM session, targeting the most recent untaken high / low.

Rules (one trade per day at most, NQ and ES tested separately, 1-minute data, 5 years):
- NY AM starts 9:30 ET. A 1m fair value gap (FVG) is three candles where candle 3 does not overlap candle 1.
- Inversion (IFVG): a 1-minute candle CLOSES through the whole gap (below a bullish gap's bottom -> short,
  above a bearish gap's top -> long). We take the FIRST inversion that happens from 9:30 to 12:00.
  fvg_source "ny"  = only gaps that formed after 9:30 count (main reading).
  fvg_source "any" = gaps that formed earlier in the night also count, if they were not inverted before 9:30.
- Entry: market at the open of the next 1-minute candle, 1 tick worse (slippage).
- Stop:  "gap_edge" = the far side of the inverted gap (long: the gap's bottom, short: its top).
         "swing"    = lowest low (long) / highest high (short) from the gap's first candle to the inversion candle.
- Target (picked when the inversion candle closes):
         "swing_1m" = the most recent 1-minute swing high (long) / swing low (short) that price has not taken
                      yet and that sits beyond the entry. Swing = higher/lower than the 2 candles on each side.
         "swing_5m" = same on 5-minute candles.
         "session"  = nearest untaken high/low of yesterday's NY session (9:30-16:00), Asia (18-00),
                      London (00-07) or pre-market (07-09:30).
  No target available -> no trade that day (counted as skipped).
- Exit: target needs to trade 1 tick through (limit order); stop fills 1 tick worse; if stop and target are both
  inside the same 1-minute candle we count the STOP (conservative); still open at 3:59 PM -> closed at that
  candle's close (flat by 4 PM ET, prop rule).
- R = result in points / risk in points (entry to stop). $ = per micro (MNQ $2/pt, MES $5/pt) after a $0.62/side
  PLACEHOLDER commission.
Prices are back-adjusted across contract rolls (rolls happen at night, never during the trade).

Run:  python -m backtester.studies.ny_am_first_ifvg   -> results/ny_am_first_ifvg/
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import to_ny, trading_day
from backtester.studies.daily_fvg_first_touch import _md

MARKETS = {"NQ": ("data/raw/NQ.v.0_ohlcv-1m", 0.25, 2.0, "MNQ"), "ES": ("data/raw/ES.v.0_ohlcv-1m", 0.25, 5.0, "MES")}
COMM = 0.62
OPEN, SIG_END, FLAT = 9 * 60 + 30, 12 * 60, 16 * 60
STOPS = ("gap_edge", "swing")
TARGETS = ("swing_1m", "swing_5m", "session")
SOURCES = ("ny", "any")


def fractal(x: np.ndarray, high: bool, last_ok: int, n: int = 2) -> np.ndarray:
    """Indices i (<= last_ok - n, so known by then) that are swing highs / lows."""
    if last_ok - n < n:
        return np.empty(0, int)
    from numpy.lib.stride_tricks import sliding_window_view
    w = sliding_window_view(x[: last_ok + 1], 2 * n + 1)
    centre = x[n: last_ok + 1 - n]
    ok = centre >= w.max(1) if high else centre <= w.min(1)
    return np.flatnonzero(ok) + n


def recent_untaken(x: np.ndarray, end: int, level_beyond: float, high: bool) -> float | None:
    """Most recent swing (by time) in x[:end+1] not taken out through `end`, beyond `level_beyond`."""
    idx = fractal(x, high, end)
    for i in idx[::-1]:
        v = x[i]
        after = x[i + 1: end + 1]
        if high:
            if v > level_beyond and (after.size == 0 or after.max() < v):
                return float(v)
        else:
            if v < level_beyond and (after.size == 0 or after.min() > v):
                return float(v)
    return None


def find_signal(h, l, c, mins, k0, src):
    """First inversion in the signal window. Returns (j, direction, bottom, top, first_bar) or None.
    k0 = first 9:30 bar index (day-relative)."""
    n = len(c)
    best = None
    start_k = 2 if src == "any" else k0 + 2
    for k in range(start_k, n):
        if k > k0 and mins[k] >= FLAT:
            break
        if l[k] > h[k - 2]:            # bullish gap -> inverted by close below bottom -> short
            bot, top, d = h[k - 2], l[k], -1
            hit = np.flatnonzero(c[k + 1:] < bot)
        elif h[k] < l[k - 2]:          # bearish gap -> inverted by close above top -> long
            bot, top, d = h[k], l[k - 2], 1
            hit = np.flatnonzero(c[k + 1:] > top)
        else:
            continue
        if not hit.size:
            continue
        j = k + 1 + hit[0]
        if j < k0 or mins[j] >= SIG_END:
            continue  # inverted before 9:30 (already used) or after the window
        if best is None or j < best[0]:
            best = (j, d, bot, top, k - 2)
        elif j == best[0] and d != best[1]:
            best = (j, 0, bot, top, k - 2)  # opposite inversions on the same candle -> skip
    return best if best and best[1] != 0 else None


def run_market(name, path, tick, pt):
    raw = load_bars(path)
    adj, _ = back_adjust(raw)
    o, h, l, c = (adj[x].to_numpy() for x in ("open", "high", "low", "close"))
    ny = to_ny(adj.index)
    mins = np.asarray(ny.hour * 60 + ny.minute)
    td = np.asarray(trading_day(adj.index))
    starts = np.flatnonzero(np.r_[True, td[1:] != td[:-1]])
    ends = np.r_[starts[1:], len(td)]
    rows = []
    prev_rth = None  # (high, low) of previous trading day's 9:30-16:00
    for a, b in zip(starts, ends):
        m = mins[a:b]
        rth = np.flatnonzero((m >= OPEN) & (m < FLAT))
        if len(rth) < 60:
            prev_rth = None
            continue
        k0, kl = rth[0], rth[-1]
        dh, dl, dc, do = h[a:b], l[a:b], c[a:b], o[a:b]
        sess = {"asia": (m >= 18 * 60), "london": (m < 7 * 60), "premarket": (m >= 7 * 60) & (m < OPEN)}
        levels_hi, levels_lo = [], []
        for nm, msk in sess.items():
            ii = np.flatnonzero(msk[:k0])
            if ii.size:
                levels_hi.append((dh[ii].max(), ii[-1]))
                levels_lo.append((dl[ii].min(), ii[-1]))
        if prev_rth is not None:
            levels_hi.append((prev_rth[0], -1))
            levels_lo.append((prev_rth[1], -1))
        for src in SOURCES:
            sig = find_signal(dh, dl, dc, m, k0, src)
            if sig is None:
                continue
            j, d, bot, top, f0 = sig
            if j + 1 > kl:
                continue
            day = pd.Timestamp(td[a])
            entry = do[j + 1] + d * tick
            stops = {"gap_edge": bot if d == 1 else top,
                     "swing": dl[f0:j + 1].min() if d == 1 else dh[f0:j + 1].max()}
            # targets: look back up to 2 days of 1m data before the signal (global index)
            g_end = a + j
            g0 = max(0, g_end - 2 * 1380)
            seg_h, seg_l = h[g0:g_end + 1], l[g0:g_end + 1]
            ref = dc[j]
            tg = {"swing_1m": recent_untaken(seg_h if d == 1 else seg_l, len(seg_h) - 1, ref, d == 1)}
            # 5m candles (clock aligned), only those closed by the inversion candle's close
            t = adj.index[g0:g_end + 1]
            b5 = (t.floor("5min"))
            closed = (b5 + pd.Timedelta("5min")) <= adj.index[g_end] + pd.Timedelta("1min")
            s5 = pd.DataFrame({"h": seg_h[closed], "l": seg_l[closed]}, index=b5[closed]).groupby(level=0).agg(
                {"h": "max", "l": "min"})
            x5 = (s5.h if d == 1 else s5.l).to_numpy()
            v5 = recent_untaken(x5, len(x5) - 1, ref, d == 1) if len(x5) else None
            # the 5m swing must also be untaken by 1m candles in the still-forming 5m bar
            if v5 is not None:
                tail = seg_h[~closed] if d == 1 else seg_l[~closed]
                if tail.size and ((d == 1 and tail.max() >= v5) or (d == -1 and tail.min() <= v5)):
                    v5 = None
            tg["swing_5m"] = v5
            cand = []
            for lv, last_i in (levels_hi if d == 1 else levels_lo):
                after = (dh if d == 1 else dl)[last_i + 1: j + 1]  # last_i = -1 (yesterday) -> whole night
                if d == 1 and lv > ref and (after.size == 0 or after.max() < lv):
                    cand.append(lv)
                if d == -1 and lv < ref and (after.size == 0 or after.min() > lv):
                    cand.append(lv)
            tg["session"] = (min(cand) if d == 1 else max(cand)) if cand else None
            for sname, stop in stops.items():
                for tname, target in tg.items():
                    base = {"market": name, "fvg_source": src, "stop": sname, "target": tname, "day": day,
                            "signal_time": ny[a + j].strftime("%H:%M"), "direction": "long" if d == 1 else "short",
                            "gap_pts": top - bot}
                    if target is None or d * (target - entry) <= 0 or d * (entry - stop) <= 0:
                        rows.append({**base, "skipped": True,
                                     "skip_reason": "no target" if target is None else
                                     ("target behind entry" if d * (target - entry) <= 0 else "stop behind entry")})
                        continue
                    risk = d * (entry - stop)
                    res, px, ex_i = "time", None, None
                    dd = 0.0
                    for q in range(j + 1, kl + 1):
                        adverse = (entry - dl[q]) if d == 1 else (dh[q] - entry)
                        dd = max(dd, adverse)
                        s_hit = dl[q] <= stop if d == 1 else dh[q] >= stop
                        t_hit = dh[q] >= target + tick if d == 1 else dl[q] <= target - tick
                        if s_hit:
                            res = "stop"
                            px = (min(do[q], stop) - tick) if d == 1 else (max(do[q], stop) + tick)
                            if q == j + 1:
                                px = stop - tick if d == 1 else stop + tick
                            ex_i = q
                            break
                        if t_hit:
                            res, px, ex_i = "target", target, q
                            break
                    if px is None:
                        px, ex_i = dc[kl], kl
                    pnl = d * (px - entry)
                    rows.append({**base, "skipped": False, "entry": entry, "stop_px": stop, "target_px": target,
                                 "risk_pts": risk, "target_pts": d * (target - entry), "planned_rr": d * (target - entry) / risk,
                                 "exit_time": ny[a + ex_i].strftime("%H:%M"), "result": res, "pnl_pts": pnl,
                                 "r": pnl / risk, "drawdown_pts": min(dd, risk + tick),
                                 "usd_per_micro": pnl * pt - 2 * COMM})
        prev_rth = (h[a + k0:a + kl + 1].max(), l[a + k0:a + kl + 1].min())
    return pd.DataFrame(rows)


def streak(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def summarize(T: pd.DataFrame, months: float) -> pd.DataFrame:
    out = []
    for key, g in T.groupby(["market", "fvg_source", "stop", "target"], sort=False):
        t = g[~g.skipped]
        if t.empty:
            continue
        out.append({"market": key[0], "fvg_source": key[1], "stop": key[2], "target": key[3],
                    "trades": len(t), "skipped_days": int(g.skipped.sum()),
                    "trades_per_month": round(len(t) / months, 1),
                    "win_rate_pct": round(100 * (t.result == "target").mean(), 1),
                    "stopped_pct": round(100 * (t.result == "stop").mean(), 1),
                    "closed_at_4pm_pct": round(100 * (t.result == "time").mean(), 1),
                    "green_pct": round(100 * (t.pnl_pts > 0).mean(), 1),
                    "avg_r": round(t.r.mean(), 3), "total_r": round(t.r.sum(), 1),
                    "median_risk_pts": round(t.risk_pts.median(), 2),
                    "median_target_pts": round(t.target_pts.median(), 2),
                    "median_planned_rr": round(t.planned_rr.median(), 2),
                    "longest_losing_streak": streak((t.pnl_pts <= 0).tolist()),
                    "usd_per_micro_per_month": round(t.usd_per_micro.sum() / months, 0),
                    "years_positive": f"{int((t.groupby(t.day.dt.year).r.sum() > 0).sum())}/{t.day.dt.year.nunique()}"})
    return pd.DataFrame(out)


def by_year(T: pd.DataFrame) -> pd.DataFrame:
    t = T[~T.skipped]
    g = t.groupby(["market", "fvg_source", "stop", "target", t.day.dt.year.rename("year")], sort=False)
    return g.agg(trades=("r", "size"), win_rate_pct=("result", lambda s: round(100 * (s == "target").mean(), 1)),
                 avg_r=("r", lambda s: round(s.mean(), 3)), total_r=("r", lambda s: round(s.sum(), 1))).reset_index()


def run(out_dir=Path("results/ny_am_first_ifvg")) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    T = pd.concat([run_market(m, p, tick, pt) for m, (p, tick, pt, _) in MARKETS.items()], ignore_index=True)
    T.to_csv(out / "all_trades.csv", index=False)
    span = (T.day.max() - T.day.min()).days / 30.44
    S = summarize(T, span)
    Y = by_year(T)
    S.to_csv(out / "summary.csv", index=False)
    Y.to_csv(out / "by_year.csv", index=False)
    t = T[~T.skipped]
    D = t.groupby(["market", "fvg_source", "stop", "target", "direction"], sort=False).agg(
        trades=("r", "size"), win_rate_pct=("result", lambda s: round(100 * (s == "target").mean(), 1)),
        avg_r=("r", lambda s: round(s.mean(), 3))).reset_index()
    D.to_csv(out / "by_direction.csv", index=False)
    t2 = t.assign(signal_half_hour=t.signal_time.str[:2] + ":" + np.where(t.signal_time.str[3:].astype(int) < 30, "00", "30"))
    H = t2.groupby(["market", "fvg_source", "stop", "target", "signal_half_hour"], sort=False).agg(
        trades=("r", "size"), win_rate_pct=("result", lambda s: round(100 * (s == "target").mean(), 1)),
        avg_r=("r", lambda s: round(s.mean(), 3))).reset_index()
    H.to_csv(out / "by_signal_time.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# First 1m IFVG of NY AM -> most recent untaken high/low\n\n```\n" + __doc__ + "```\n\n## Summary\n\n"
                 + _md(S) + "\n\n## By year\n\n" + _md(Y) + "\n\n## By direction\n\n" + _md(D)
                 + "\n\n## By signal time\n\n" + _md(H) + "\n")
    return {"T": T, "S": S, "Y": Y, "D": D, "H": H}


if __name__ == "__main__":
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    r = run()
    print(r["S"].to_string(index=False))
