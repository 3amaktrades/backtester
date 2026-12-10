"""Daily VOLUME IMBALANCES (NQ and ES) traded with the final FVG plan, alone and added to it.

Daily volume imbalance: two back-to-back daily candles (18:00-17:00 New York) whose BODIES do not overlap while
their wicks do. Example (ES, Dec 2026): Fri Nov 27 closed 7,310.50, the next daily candle opened 7,318.00 and its
low (7,309.25) overlapped Friday's range -> bullish imbalance 7,310.50-7,318.00. Price coming down into 7,318 is
the tap; 7,310.50 is the far edge (stop).
  bullish: lower body edge of day 2 > upper body edge of day 1, and day 2 low <= day 1 high.
  bearish: the mirror image.
Known at the close of day 2 (like an FVG at the close of candle 3). Tiny imbalances are common (the 1-hour daily
break makes open != previous close), so sizes are tested: all, >= 0.05 x ATR, >= 0.10 x ATR.
Trade = the final plan: first tap, overnight taps only, 1m IFVG, buy at the next 1-minute open, stop at the far
edge, half at 0.5R then breakeven, rest at 2R; 4 MNQ / 4 MES, skip if risk > $3,500; 150k account rules.
When an imbalance trade enters at the same minute as an FVG trade on the same market it is dropped (same trade).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_first_touch import _md, build_daily, first_touch
from backtester.studies.daily_fvg_gold import _Instrument
from backtester.studies.daily_fvg_ifvg import build_entries
from backtester.studies.daily_fvg_second_taps import summ

OUT = Path("results/nq_es_daily_vi")
MARKETS = {"NQ": ("data/raw/NQ.v.0_ohlcv-1m", 0.25, 2.0), "ES": ("data/raw/ES.v.0_ohlcv-1m", 0.25, 5.0)}
MIN_SIZES = [0.0, 0.05, 0.10]


def detect_daily_vis(daily):
    o, c, h, l = (daily[x].to_numpy() for x in ("open", "close", "high", "low"))
    days = daily.index
    bt, bb = np.maximum(o, c), np.minimum(o, c)
    rows = []
    for k in range(1, len(daily)):
        if bb[k] > bt[k - 1] and l[k] <= h[k - 1]:
            rows.append(("bullish", bt[k - 1], bb[k], k))
        elif bt[k] < bb[k - 1] and h[k] >= l[k - 1]:
            rows.append(("bearish", bt[k], bb[k - 1], k))
    return pd.DataFrame([{"direction": d, "c1_date": days[k - 1].date(), "c2_date": days[k - 1].date(),
                          "c3_date": days[k].date(), "formation_date": days[k].date(), "top": top,
                          "bottom": bot, "ce": (top + bot) / 2, "size_pts": top - bot, "k_idx": k}
                         for d, bot, top, k in rows])


def market(name, path, tick, pt, out):
    raw = load_bars(path)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    vis = detect_daily_vis(daily)
    t = first_touch(raw, adj, offset, daily, vis)
    t.insert(0, "fvg_id", np.arange(1, len(t) + 1))
    atr = st.daily_atr(daily)
    t["atr"] = t.formation_date.map({d.date(): atr[i] for i, d in enumerate(daily.index)})
    t["size_vs_atr"] = t.size_pts / t.atr
    t.to_csv(out / f"{name.lower()}_daily_vis_and_first_taps.csv", index=False)
    with _Instrument(tick, pt):
        fills, _ = build_entries(adj, daily, t, tfs=[1], multi=[])
        fills = fills[fills.level == "A_1m"]
        L = mp.legs(adj, raw, fills, buf=0)
        T = mp.size_trades(L[L.touch_session.isin(mp.NIGHT)], 3500, fixed=(4, 3500))
    T = T.merge(t[["fvg_id", "size_vs_atr", "size_pts"]], on="fvg_id")
    T["entry_time"], T["exit_time"] = pd.to_datetime(T.entry_time), pd.to_datetime(T.exit_time)
    T["market"], T["pt"], T["R"] = name, pt, T.pnl_usd / T.risk_usd
    T.to_csv(out / f"{name.lower()}_vi_trades_overnight_4_micros.csv", index=False)
    funnel = {"market": name, "daily_vis": len(t), "median_size_pts": round(t.size_pts.median(), 2),
              "vis_>=0.05_atr": int((t.size_vs_atr >= 0.05).sum()), "vis_>=0.10_atr": int((t.size_vs_atr >= 0.10).sum()),
              "first_tapped": int(t.touched.sum()), "overnight_trades": len(T)}
    return T, funnel


def run(out_dir=OUT) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    span_m = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44
    nq = ne._load(ne.NQ_T, ne.NQ_E, "NQ", 2.0)
    es = ne._load(ne.ES_DIR / "trades_overnight_4_mes.csv", ne.ES_DIR / "entries.csv", "ES", 5.0)
    base = pd.concat([nq, es])
    vis, funnels = [], []
    for m, (path, tick, pt) in MARKETS.items():
        T, f = market(m, path, tick, pt, out)
        fvg_entries = set(base[base.market == m].entry_time)
        f["same_trade_as_fvg"] = int(T.entry_time.isin(fvg_entries).sum())
        T = T[~T.entry_time.isin(fvg_entries)]
        vis.append(T)
        funnels.append(f)
    V = pd.concat(vis)
    rows, acct = [], [ne.account_row("FVG plan only (NQ + ES)", base, span_m)]
    for mn in MIN_SIZES:
        x = V[V.size_vs_atr >= mn]
        lab = "all sizes" if mn == 0 else f">= {mn} x ATR"
        for m in ("NQ", "ES"):
            rows.append({"market": m, "vi_size": lab, **summ(x[x.market == m], span_m, "")})
        rows.append({"market": "NQ + ES", "vi_size": lab, **summ(x, span_m, "")})
        acct.append(ne.account_row(f"FVG plan + VIs {lab}", pd.concat([base, x]), span_m))
        acct.append(ne.account_row(f"VIs only {lab} (NQ + ES)", x, span_m))
    tabs = {"funnel": pd.DataFrame(funnels), "vi_trades_on_their_own": pd.DataFrame(rows).drop(columns="group"),
            "one_150k_account": pd.DataFrame(acct)}
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Daily volume imbalances with the FVG plan (NQ and ES)\n\n```\n" + __doc__ + "```\n\n")
        for k, t in tabs.items():
            t.to_csv(out / f"{k}.csv", index=False)
            fh.write(f"## {k}\n\n{_md(t)}\n\n")
    return tabs


if __name__ == "__main__":
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    for k, t in run().items():
        print(f"\n== {k} ==")
        print(t.to_string(index=False))
