"""Target the nearest unmitigated lower-timeframe FVG instead of 0.5R / session high-low.

Example, bullish daily gap 18,000-18,100. After the entry (say 18,080), look ABOVE price for bearish FVGs on the
1m / 5m / 15m / 1h chart that formed in the last 5 days and that price has NOT traded back into since they formed
(unmitigated). The target is the bottom of the nearest one (the first price that touches it), at least 10 pts
(or 25 pts) above the entry. If there is none, no trade. Sells are the mirror image.

Setups tested (same entries and stops as before):
  S2      1m IFVG, buy at once (Test 2 model A_1m), stop far edge +20             (the 75% win rate setup)
  S2b     same entry, stop far edge +5
  VI_M1   volume imbalance + 5m IFVG + first 1m FVG limit, stop 5m swing +10    (best 1m entry)
  VI_ZM   volume imbalance + 5m IFVG + 1m shift after pullback, 5m swing +10
  M1      5m IFVG + first 1m FVG limit (no volume-imbalance condition), 5m swing +10
Compared with 0.5R, 1R and the session high/low target. Costs and rules as before.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_final_reports import metrics
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs
from backtester.studies.daily_fvg_ifvg import ltf_bars
from backtester.studies.daily_fvg_timing_liquidity import add_liquidity

R = Path("results/nq_daily_fvg")
TFS = [1, 5, 15, 60]
LOOKBACK_DAYS = 5
MINS = [10, 25]


def ltf_fvg_targets(fills, adj, tfs=TFS, mins=MINS):
    h, l = adj["high"].to_numpy(), adj["low"].to_numpy()
    t_ns = adj.index.asi8
    look = LOOKBACK_DAYS * 1440 * 60_000_000_000
    out = {f"fvg_{m}m_min{d}": np.full(len(fills), np.nan) for m in tfs for d in mins}
    for m in tfs:
        B = ltf_bars(adj, m)
        for sgn in (1, -1):
            if sgn == 1:      # longs: bearish FVG above, target = its bottom = high of candle 3
                Hh, Ll = B["h"], B["l"]
                ks = np.flatnonzero(Hh[2:] < Ll[:-2]) + 2
                lvl = Hh[ks]
                Hframe = h
            else:             # shorts: bullish FVG below, target = its top = low of candle 3 (mirrored)
                Hh, Ll = -B["l"], -B["h"]
                ks = np.flatnonzero(Hh[2:] < Ll[:-2]) + 2
                lvl = Hh[ks]
                Hframe = -l
            conf = B["last"][ks]                     # 1m index where the FVG is confirmed
            for i, fr in enumerate(fills.itertuples(index=False)):
                if fr.sgn != sgn:
                    continue
                f, E = fr.fill_bar, fr.entry
                a = int(np.searchsorted(conf, int(np.searchsorted(t_ns, t_ns[f] - look)), side="left"))
                b = int(np.searchsorted(conf, f, side="left"))     # confirmed before the fill minute
                if b <= a:
                    continue
                cand = np.arange(a, b)
                cand = cand[lvl[cand] >= E + min(mins)]
                if not len(cand):
                    continue
                cand = cand[np.argsort(lvl[cand], kind="stable")]
                found = {}
                for j in cand:
                    s0 = conf[j] + 1
                    if s0 < f and Hframe[s0:f].max() >= lvl[j]:
                        continue                           # already mitigated before the entry
                    for d in mins:
                        if d not in found and lvl[j] >= E + d:
                            found[d] = lvl[j]
                    if len(found) == len(mins):
                        break
                for d, v in found.items():
                    out[f"fvg_{m}m_min{d}"][i] = v
    return fills.assign(**out)


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir=R / "ltf_fvg_targets") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, _ = back_adjust(raw)
    daily = build_daily(adj)
    fvgs = detect_daily_fvgs(daily)
    span = (adj.index[-1] - adj.index[0]).days
    e2 = pd.read_csv(R / "test2b_ifvg_stop_at_inversion/entries.csv")
    e2 = e2[e2.level == "A_1m"].copy()
    e2 = add_liquidity(e2, adj, daily, fvgs)
    e2["setup"] = "S2"
    e1 = pd.read_csv(R / "test_1m_entry/entries.csv")
    e1 = e1[e1.stop_ref == "sw5"]
    parts = [e2]
    for name, lvl, vi in (("VI_M1", "M1_FVG|sw5", True), ("VI_ZM", "ZONE_MSS|sw5", True), ("M1", "M1_FVG|sw5", False)):
        x = e1[e1.level == lvl]
        parts.append((x[x.vi_first] if vi else x).assign(setup=name))
    fills = pd.concat(parts, ignore_index=True)
    fills["level"] = fills.setup
    fills = ltf_fvg_targets(fills, adj)
    fills.to_csv(out / "entries_with_fvg_targets.csv", index=False)
    tcols = [c for c in fills.columns if c.startswith("fvg_") and c != "fvg_id"]
    targets = [("0.5R", "r", 0.5), ("1R", "r", 1), ("liq_session", "col", "liq_session")] + [(c, "col", c) for c in tcols]
    trs = []
    for setup, stops in (("S2", [("far_edge_+20", "far", 20), ("far_edge_+5", "far", 5)]),
                         ("VI_M1", [("swing_+10", "swing", 10)]), ("VI_ZM", [("swing_+10", "swing", 10)]),
                         ("M1", [("swing_+10", "swing", 10)])):
        trs.append(st.simulate(adj, raw, fills[fills.setup == setup], stops=stops, targets=targets))
    tr = pd.concat(trs, ignore_index=True)
    tr.to_parquet(out / "all_trades.parquet", index=False)
    rows = []
    for (e, s_, t_), g in tr.groupby(["entry", "stop", "target"]):
        rows.append({"setup": e, "stop": s_, "target": t_, **metrics(g, span, len(daily), 305, 305.0)})
    G = pd.DataFrame(rows)
    G.to_csv(out / "all_combinations.csv", index=False)
    cols = ["setup", "stop", "target", "trades", "trades_per_month", "win_rate_pct", "max_consecutive_losses",
            "expectancy_usd", "net_profit_usd", "profit_factor", "max_drawdown_usd", "avg_R",
            "insample_expectancy_usd", "validation_expectancy_usd", "oos_expectancy_usd", "years_profitable"]
    T = G.sort_values(["setup", "stop", "win_rate_pct"], ascending=[True, True, False])[cols]
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Lower-timeframe unmitigated FVG as the target\n\n```\n" + __doc__ + "```\n\n")
        fh.write(_md(T) + "\n")
    return {"G": G, "T": T}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 320)
    pd.set_option("display.max_rows", 200)
    print(res["T"].to_string(index=False))
