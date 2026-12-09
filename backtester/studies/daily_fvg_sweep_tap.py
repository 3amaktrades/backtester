"""Sweep second tap of a daily FVG (NQ and ES): price sweeps the first tap's low, the gap still holds, then reverses.

Example, bullish gap 18,000-18,100 (daily ATR 300 pts):
  1. First tap: price comes down into 18,100 and bounces from 18,060 (first-tap low).
  2. Price moves away at least 0.25 x ATR (75 pts) above 18,100, e.g. to 18,200 (first-tap high = the highest
     price before the sweep).
  3. Sweep: price comes back and trades BELOW 18,060 (taking the stops under the first-tap low), but not below the
     gap's far edge 18,000.
  4. Entry: 1m IFVG within 24h of the sweep, buy at the next 1-minute open.
Stops: (a) the gap's far edge 18,000; (b) 1 tick past the sweep low (the lowest price from the sweep to the IFVG).
Exits: half at 0.5R, stop to breakeven, rest at 2R, or the rest at the first-tap high (2R if that is closer than
0.5R). Sizing 4 MNQ / 4 MES, skip if risk > $3,500. 150k account rules as before.
Sells are the mirror image. Commission PLACEHOLDER $0.62/side/micro.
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
from backtester.studies.daily_fvg_first_touch import NY, _md, build_daily, detect_daily_fvgs, first_touch, session_of
from backtester.studies.daily_fvg_gold import _Instrument
from backtester.studies.daily_fvg_ifvg import build_entries
from backtester.studies.daily_fvg_second_taps import MARKETS, summ

OUT = Path("results/nq_es_sweep_tap")
LEAVE_ATR = 0.25


def sweeps(adj, touches, atr_by_date):
    h, l = adj["high"].to_numpy(), adj["low"].to_numpy()
    idx = adj.index
    ny = idx.tz_convert(NY)
    mod = np.asarray(ny.hour * 60 + ny.minute)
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
        end = t + int(broke[0]) if len(broke) else len(L)
        away = np.flatnonzero(H[t + 1:end] >= near + leave)
        if not len(away):
            continue
        a = t + 1 + int(away[0])
        tap_low = float(L[t:a + 1].min())
        sw = np.flatnonzero(L[a + 1:end] < tap_low)        # sweep without trading through the far edge
        if not len(sw):
            continue
        s = a + 1 + int(sw[0])
        d = r._asdict()
        d.update({"touch_time_utc": idx[s], "touch_session": session_of(int(mod[s])), "touched": True,
                  "first_tap_low": tap_low, "first_tap_high": float(H[t:s].max()),
                  "sweep_depth_pts": tap_low - float(L[s]), "first_tap_time_utc": idx[t]})
        out.append(d)
    return pd.DataFrame(out)


def _runner_high(fr, E, d):
    v = fr.first_tap_high
    return v if np.isfinite(v) and v > E + 0.5 * d + 0.25 else E + 2 * d


def market(name, path, tick, pt):
    raw = load_bars(path)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    t1 = first_touch(raw, adj, offset, daily, detect_daily_fvgs(daily))
    t1.insert(0, "fvg_id", np.arange(1, len(t1) + 1))
    atr = st.daily_atr(daily)
    S = sweeps(adj, t1, {d.date(): atr[i] for i, d in enumerate(daily.index)})
    out = []
    with _Instrument(tick, pt):
        fills, _ = build_entries(adj, daily, S, tfs=[1], multi=[])
        fills = fills[fills.level == "A_1m"].merge(S[["fvg_id", "first_tap_high", "first_tap_low"]], on="fvg_id")
        for stop_name, f, buf in (("gap edge", fills, 0.0), ("sweep low", fills.assign(far=fills.swing), tick)):
            for runner_name, fn in (("2R", None), ("first-tap high", _runner_high)):
                L = mp.legs(adj, raw, f, buf=buf, runner=fn)
                T = mp.size_trades(L, 3500, fixed=(4, 3500))
                if T.empty:
                    continue
                T["stop_at"], T["runner"] = stop_name, runner_name
                out.append(T)
    T = pd.concat(out, ignore_index=True)
    gs = fills.set_index("fvg_id")
    T["gap_size"] = pd.cut(T.fvg_id.map(gs.size_pts / gs.atr), [0, 0.15, 0.35, np.inf], labels=["small", "medium", "big"])
    T["market"], T["pt"] = name, pt
    T["R"] = T.pnl_usd / T.risk_usd
    T["overnight"] = T.touch_session.isin(mp.NIGHT)
    T["entry_time"], T["exit_time"] = pd.to_datetime(T.entry_time), pd.to_datetime(T.exit_time)
    funnel = {"market": name, "first_taps": int(t1.touched.sum()), "sweeps_found": len(S),
              "sweeps_with_ifvg_entry": len(fills),
              "median_sweep_depth_pts": round(S.sweep_depth_pts.median(), 1)}
    return T, S, funnel


def run(out_dir=OUT) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    span_m = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44
    trades, funnels = {}, []
    for m, (path, tick, pt, micro) in MARKETS.items():
        T, S, f = market(m, path, tick, pt)
        S.to_csv(out / f"{m.lower()}_sweeps.csv", index=False)
        T.to_csv(out / f"{m.lower()}_sweep_trades_4_{micro.lower()}.csv", index=False)
        trades[m] = T
        funnels.append(f)
    rows = []
    for m, T in trades.items():
        for (stop_at, runner), g in T.groupby(["stop_at", "runner"]):
            for scope, mask in (("overnight", g.overnight), ("any session", np.ones(len(g), bool))):
                rows.append({"market": m, "stop": stop_at, "runner": runner, "taps": scope,
                             "median_risk_usd": round(g[mask].risk_usd.median(), 0), **summ(g[mask], span_m, "")})
    Sx = pd.DataFrame(rows).drop(columns="group")
    nq1 = ne._load(ne.NQ_T, ne.NQ_E, "NQ", 2.0)
    es1 = ne._load(ne.ES_DIR / "trades_overnight_4_mes.csv", ne.ES_DIR / "entries.csv", "ES", 5.0)
    base = pd.concat([nq1, es1])
    allT = pd.concat(trades.values())
    acct = [ne.account_row("first taps only (NQ + ES)", base, span_m)]
    for (stop_at, runner), g in allT.groupby(["stop_at", "runner"]):
        for scope, mask in (("overnight", g.overnight), ("any session", np.ones(len(g), bool))):
            acct.append(ne.account_row(f"+ sweeps {scope}, stop {stop_at}, runner {runner}",
                                       pd.concat([base, g[mask]]), span_m))
    A = pd.DataFrame(acct)
    tabs = {"funnel": pd.DataFrame(funnels), "sweep_taps_on_their_own": Sx, "one_150k_account_4MNQ_4MES": A}
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Sweep second tap of daily FVGs (NQ and ES)\n\n```\n" + __doc__ + "```\n\n")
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
