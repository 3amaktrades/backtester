"""Second and third taps of a daily FVG (NQ and ES), same setup as the first-tap plan.

Example, bullish gap 18,000-18,100 (daily ATR 300 pts):
  1st tap: price comes down into 18,100 (the first-tap plan trades this one).
  The gap holds: price never trades below 18,000.
  Price leaves: it rises at least 0.25 x ATR (75 pts) above 18,100, to 18,175 or higher.
  2nd tap: price comes back down into 18,100 again, still without having broken 18,000. Take the same setup:
           1m IFVG within 24h, buy at the next 1-minute open, stop 18,000, half at 0.5R then breakeven, rest at 2R.
  3rd tap: the same again after the 2nd tap.
Sells are the mirror image. Sizing: 4 MNQ / 4 MES, skip if risk > $3,500. Account: one 150k account, $7,500 max
loss trailing end of day (open drawdown counted), $4,500 daily limit. Commission PLACEHOLDER $0.62/side/micro.
A second-tap trade can be open at the same time as the first-tap trade on the same gap; both are kept.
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
from backtester.studies.daily_fvg_first_touch import (NY, _md, build_daily, detect_daily_fvgs, first_touch,
                                                      session_of)
from backtester.studies.daily_fvg_gold import _Instrument, _streak
from backtester.studies.daily_fvg_ifvg import build_entries

OUT = Path("results/nq_es_second_taps")
MARKETS = {"NQ": ("data/raw/NQ.v.0_ohlcv-1m", 0.25, 2.0, "MNQ"), "ES": ("data/raw/ES.v.0_ohlcv-1m", 0.25, 5.0, "MES")}
LEAVE_ATR = 0.25
MAX_TAP = 3


def later_taps(adj, touches, atr_by_date):
    """Rows like first_touch's output, one per 2nd / 3rd tap."""
    h, l = adj["high"].to_numpy(), adj["low"].to_numpy()
    idx = adj.index
    mod = np.asarray(idx.tz_convert(NY).hour * 60 + idx.tz_convert(NY).minute)
    out = []
    for r in touches[touches.touched].itertuples(index=False):
        bull = r.direction == "bullish"
        H, L = (h, l) if bull else (-l, -h)
        near, far = (r.top, r.bottom) if bull else (-r.bottom, -r.top)
        leave = LEAVE_ATR * atr_by_date[r.formation_date]
        if not np.isfinite(leave):
            continue
        t = int(idx.searchsorted(pd.Timestamp(r.touch_time_utc)))
        broke = np.flatnonzero(L[t:] < far)
        end = t + int(broke[0]) if len(broke) else len(L)      # first bar trading through the far edge
        for k in range(2, MAX_TAP + 1):
            away = np.flatnonzero(H[t + 1:end] >= near + leave)
            if not len(away):
                break
            a = t + 1 + int(away[0])
            back = np.flatnonzero(L[a + 1:end + 1] <= near)
            if not len(back):
                break
            t = a + 1 + int(back[0])
            if t >= len(L):
                break
            d = r._asdict()
            d.update({"tap_no": k, "touch_time_utc": idx[t], "touch_session": session_of(int(mod[t])),
                      "touched": True})
            out.append(d)
            if t >= end:          # this tap bar itself broke the far edge: no later taps
                break
    return pd.DataFrame(out)


def market_trades(name, path, tick, pt):
    raw = load_bars(path)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    fvgs = detect_daily_fvgs(daily)
    t1 = first_touch(raw, adj, offset, daily, fvgs)
    t1.insert(0, "fvg_id", np.arange(1, len(t1) + 1))
    atr = st.daily_atr(daily)
    atr_by_date = {d.date(): atr[i] for i, d in enumerate(daily.index)}
    taps = later_taps(adj, t1, atr_by_date)
    taps["gap_id"] = taps.fvg_id
    taps["fvg_id"] = taps.gap_id * 10 + taps.tap_no          # unique id per tap
    with _Instrument(tick, pt):
        fills, _ = build_entries(adj, daily, taps, tfs=[1], multi=[])
        fills = fills[fills.level == "A_1m"]
        L = mp.legs(adj, raw, fills, buf=0)
        T = mp.size_trades(L, 3500, fixed=(4, 3500))
    T = T.merge(taps[["fvg_id", "gap_id", "tap_no"]], on="fvg_id")
    gs = fills.set_index("fvg_id")
    T["gap_size"] = pd.cut(T.fvg_id.map(gs.size_pts / gs.atr), [0, 0.15, 0.35, np.inf],
                           labels=["small", "medium", "big"])
    T["market"], T["pt"] = name, pt
    T["R"] = T.pnl_usd / T.risk_usd
    T["overnight"] = T.touch_session.isin(mp.NIGHT)
    T["entry_time"], T["exit_time"] = pd.to_datetime(T.entry_time), pd.to_datetime(T.exit_time)
    funnel = {"market": name, "first_taps": int(t1.touched.sum()),
              **{f"tap{k}_found": int((taps.tap_no == k).sum()) for k in range(2, MAX_TAP + 1)},
              **{f"tap{k}_traded_any_session": int((T.tap_no == k).sum()) for k in range(2, MAX_TAP + 1)},
              **{f"tap{k}_traded_overnight": int(((T.tap_no == k) & T.overnight).sum()) for k in range(2, MAX_TAP + 1)}}
    return T, taps, funnel


def summ(T, span_m, name):
    if T.empty:
        return {"group": name, "trades": 0}
    y = T.groupby(T.exit_time.dt.year).pnl_usd.sum()
    return {"group": name, "trades": len(T), "trades_per_month": round(len(T) / span_m, 2),
            "green_pct": round(100 * (T.pnl_usd > 0).mean(), 0), "avg_R": round(T.R.mean(), 2),
            "usd_per_month": round(T.pnl_usd.sum() / span_m, 0),
            "longest_losing_streak": _streak(T.sort_values("exit_time").pnl_usd),
            "years_green": f"{int((y[y.index >= 2022] > 0).sum())}/{int((y.index >= 2022).sum())}",
            **{f"usd_{k}": round(v, 0) for k, v in y.items() if k >= 2022}}


def run(out_dir=OUT) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    span_m = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44
    trades, funnels = {}, []
    for m, (path, tick, pt, micro) in MARKETS.items():
        T, taps, f = market_trades(m, path, tick, pt)
        taps.to_csv(out / f"{m.lower()}_later_taps.csv", index=False)
        T.to_csv(out / f"{m.lower()}_later_tap_trades_4_{micro.lower()}.csv", index=False)
        trades[m], funnels = T, funnels + [f]
    rows = []
    for m, T in trades.items():
        for k in (2, 3):
            for scope, mask in (("overnight", T.overnight), ("any session", np.ones(len(T), bool))):
                rows.append({"market": m, "tap": k, "taps": scope, **summ(T[(T.tap_no == k) & mask], span_m, "")})
        for g_ in ("small", "medium", "big"):
            x = T[(T.tap_no == 2) & (T.gap_size == g_)]
            rows.append({"market": m, "tap": 2, "taps": f"any session, {g_} gaps", **summ(x, span_m, "")})
    S = pd.DataFrame(rows).drop(columns="group")
    # combined account
    nq1 = ne._load(ne.NQ_T, ne.NQ_E, "NQ", 2.0)
    es1 = ne._load(ne.ES_DIR / "trades_overnight_4_mes.csv", ne.ES_DIR / "entries.csv", "ES", 5.0)
    base = pd.concat([nq1, es1])
    later = pd.concat(trades.values())
    acct = [ne.account_row("first taps only (NQ + ES)", base, span_m)]
    for label, mask in (("+ 2nd taps overnight", (later.tap_no == 2) & later.overnight),
                        ("+ 2nd & 3rd taps overnight", later.overnight),
                        ("+ 2nd taps any session", later.tap_no == 2),
                        ("+ 2nd taps overnight + any-session big gaps", (later.tap_no == 2) & (later.overnight | (later.gap_size == "big")))):
        acct.append(ne.account_row(f"first taps {label}", pd.concat([base, later[mask]]), span_m))
    A = pd.DataFrame(acct)
    F = pd.DataFrame(funnels)
    tabs = {"funnel": F, "later_taps_on_their_own": S, "one_150k_account_4MNQ_4MES": A}
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Second and third taps of daily FVGs (NQ and ES)\n\n```\n" + __doc__ + "```\n\n")
        for k, t in tabs.items():
            t.to_csv(out / f"{k}.csv", index=False)
            fh.write(f"## {k}\n\n{_md(t)}\n\n")
    return tabs


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    for k, t in run().items():
        print(f"\n== {k} ==")
        print(t.to_string(index=False))
