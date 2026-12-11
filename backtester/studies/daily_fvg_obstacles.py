"""Daily gap plan: does liquidity sitting in the way change the trade?

Trades = the current plan (flat by 4 PM, NQ + ES, 4 + 4 micros, 1 of 4 off at 0.5R, 3 run to 2R with breakeven,
followers on, skip risk > $3,500): flat_by_4pm/trades_picked_plan_2.csv.

For each trade we look at the chart at the moment of entry (only candles already closed, no look-ahead) and ask:
AHEAD = between the entry and the 2R target (in the way of the move):
- equal_highs: two 15-minute swing highs (for a long; swing lows for a short) within 3% of a daily range of each
  other, both formed in the last 5 trading days and both still untaken. Classic "equal highs" resting liquidity.
- accumulation: a tight range, 8 hours in a row (8 one-hour candles) whose whole high-to-low is at most 20% of a daily
  range, in the last 5 trading days, whose top (long) / bottom (short) has not been taken since.
- gap_4h: an unmitigated 4-hour fair value gap pointing AGAINST the trade (bearish gap above a long, bullish gap
  below a short), formed in the last 5 trading days and never touched since.
BEHIND = beyond the stop, within 1R past it (liquidity under a long's stop that could pull price into the stop):
- equal_lows_behind (long; equal highs above a short's stop) and accumulation_behind, same definitions.
"daily range" = 14-day average daily high-low, measured the day before.

Results with vs without each condition: trades, green %, reach 0.5R %, reach 2R %, avg R, $/month, and 2022-24
vs 2025-26.

Run:  python -m backtester.studies.daily_fvg_obstacles  -> .../flat_by_4pm/obstacles/
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import to_ny
from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies.daily_fvg_first_touch import _md, build_daily
from backtester.studies.ny_am_sweep import build_levels, htf

FB = Path("results/es_ym_daily_fvg/nq_and_es/either_index/flat_by_4pm")
OUT = FB / "obstacles"
PATHS = {"NQ": "data/raw/NQ.v.0_ohlcv-1m", "ES": "data/raw/ES.v.0_ohlcv-1m"}
ENTRIES = {"NQ": (ne.NQ_E, "S2"), "ES": (ne.ES_DIR / "entries.csv", "A_1m")}
EQ_TOL, ACC_LEN, ACC_MAX, LOOK = 0.03, 8, 0.20, 5 * 1380
FEATS = ["equal_highs", "accumulation", "gap_4h", "equal_lows_behind", "accumulation_behind"]


def directions():
    out = {}
    for m, (p, lvl) in ENTRIES.items():
        e = pd.read_csv(p)
        e = e[(e.level == lvl) | (e.get("setup", pd.Series(index=e.index, dtype=str)) == lvl)].drop_duplicates("fvg_id")
        out[m] = dict(zip(e.fvg_id, np.where(e.direction == "bullish", 1, -1)))
    return out


def features_for_market(m, T):
    raw = load_bars(PATHS[m])
    adj, _ = back_adjust(raw)
    H, L, O = adj.high.to_numpy(), adj.low.to_numpy(), adj.open.to_numpy()
    ny = to_ny(adj.index)
    nyn = ny.tz_localize(None)
    daily = build_daily(adj)
    atr = (daily.high - daily.low).rolling(14).mean().shift(1)
    lv = build_levels(adj, ny, H, L)
    s15 = lv[lv.tf == "15m"]
    g4 = lv[lv.tf == "gap_4h"]
    h1, l1, f1, la1 = htf(adj, ny, "1h")
    rows = []
    for r in T.itertuples(index=False):
        ei = int(nyn.searchsorted(pd.Timestamp(r.entry_time)))
        d = r.d
        entry = O[ei] + d * 0.25
        R = r.stop_pts
        stop, tgt = entry - d * R, entry + d * 2 * R
        day = daily.index[daily.index.searchsorted(pd.Timestamp(r.trade_day), side="right") - 1]
        a = atr.get(day, np.nan)
        f = {"entry_px": entry}
        live = s15[(s15.live_from <= ei) & ((s15.taken < 0) | (s15.taken >= ei)) & (s15.live_from > ei - LOOK)]

        def eq(side, lo, hi):
            p = np.sort(live[live.side == side].price.to_numpy())
            p = p[(p > lo) & (p < hi)]
            return bool(len(p) >= 2 and np.any(np.diff(p) <= EQ_TOL * a))

        # accumulation boxes (1h candles fully closed before entry, within LOOK)
        closed = np.flatnonzero((la1 < ei) & (la1 >= ei - LOOK))
        boxes = []
        for k in range(len(closed) - ACC_LEN + 1):
            idx = closed[k:k + ACC_LEN]
            if idx[-1] - idx[0] != ACC_LEN - 1:
                continue
            top, bot = h1[idx].max(), l1[idx].min()
            if top - bot <= ACC_MAX * a:
                end = la1[idx[-1]]
                boxes.append((top, bot, H[end + 1:ei].max(initial=-np.inf), L[end + 1:ei].min(initial=np.inf)))

        def acc(side, lo, hi):
            for top, bot, hmax, lmin in boxes:
                if side == "high" and lo < top < hi and hmax < top:
                    return True
                if side == "low" and lo < bot < hi and lmin > bot:
                    return True
            return False

        if d == 1:
            f["equal_highs"] = eq("high", entry, tgt)
            f["accumulation"] = acc("high", entry, tgt)
            gg = g4[(g4.side == "high") & (g4.live_from <= ei) & ((g4.taken < 0) | (g4.taken >= ei)) & (g4.live_from > ei - LOOK)]
            f["gap_4h"] = bool(((gg.price > entry) & (gg.price < tgt)).any())
            f["equal_lows_behind"] = eq("low", stop - R, stop)
            f["accumulation_behind"] = acc("low", stop - R, stop)
        else:
            f["equal_highs"] = eq("low", tgt, entry)
            f["accumulation"] = acc("low", tgt, entry)
            gg = g4[(g4.side == "low") & (g4.live_from <= ei) & ((g4.taken < 0) | (g4.taken >= ei)) & (g4.live_from > ei - LOOK)]
            f["gap_4h"] = bool(((gg.price < entry) & (gg.price > tgt)).any())
            f["equal_lows_behind"] = eq("high", stop, stop + R)
            f["accumulation_behind"] = acc("high", stop, stop + R)
        rows.append(f)
    return pd.DataFrame(rows, index=T.index)


def stats(t, months):
    return {"trades": len(t), "green_pct": round(100 * (t.pnl_usd > 0).mean(), 1),
            "reach_0.5R_pct": round(100 * (t.leg1_pts > 0).mean(), 1),
            "reach_2R_pct": round(100 * (t.leg2_pts >= 1.95 * t.stop_pts).mean(), 1),
            "avg_r": round(t.R.mean(), 3), "usd_per_month": round(t.pnl_usd.sum() / months, 0),
            "avg_r_2022_24": round(t[t.yr <= 2024].R.mean(), 3), "avg_r_2025_26": round(t[t.yr >= 2025].R.mean(), 3),
            "green_2022_24": round(100 * (t[t.yr <= 2024].pnl_usd > 0).mean(), 1),
            "green_2025_26": round(100 * (t[t.yr >= 2025].pnl_usd > 0).mean(), 1)}


def run(out_dir=OUT):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    T = pd.read_csv(FB / "trades_picked_plan_2.csv", parse_dates=["entry_time", "exit_time", "trade_day"])
    dirs = directions()
    other = {"NQ": "ES", "ES": "NQ"}
    T["d"] = [dirs[m if k == "own" else other[m]].get(f) for m, k, f in zip(T.market, T.kind, T.fvg_id)]
    assert T.d.notna().all(), "direction missing"
    T["d"] = T.d.astype(int)
    T["yr"] = T.entry_time.dt.year
    F = pd.concat([features_for_market(m, T[T.market == m]) for m in ("NQ", "ES")])
    T = T.join(F)
    T["any_ahead"] = T.equal_highs | T.accumulation | T.gap_4h
    T["any_behind"] = T.equal_lows_behind | T.accumulation_behind
    T.to_csv(out / "trades_with_conditions.csv", index=False)
    months = (T.entry_time.max() - T.entry_time.min()).days / 30.44
    rows = [{"market": "both", "condition": "ALL TRADES", "has_it": "-", **stats(T, months)}]
    for mk, g in (("both", T), ("NQ", T[T.market == "NQ"]), ("ES", T[T.market == "ES"])):
        for c in FEATS + ["any_ahead", "any_behind"]:
            for v in (True, False):
                s = g[g[c] == v]
                if len(s):
                    rows.append({"market": mk, "condition": c, "has_it": "yes" if v else "no", **stats(s, months)})
    S = pd.DataFrame(rows)
    S.to_csv(out / "summary.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Liquidity in the way of the daily gap plan\n\n```\n" + __doc__ + "```\n\n" + _md(S) + "\n")
    return S, T


if __name__ == "__main__":
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    S, T = run()
    print(S.to_string(index=False))
