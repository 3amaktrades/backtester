"""The current daily gap plan replayed on 1-second data, next to the 1-minute test.

Same trades, entries, stops and targets (0.5R partial, breakeven, 2R runner, flat by 4 PM ET), same costs: entry and
stops 1 tick worse, targets need 1 tick through, $1.24 per micro round turn (placeholder). The only change is that
stops and targets are checked second by second, so when one 1-minute candle holds both we see which came first. If
both fall inside the same SECOND, the stop still counts first.

Run:  python -m backtester.studies.daily_fvg_1s_check            (needs data/raw/plan_1s, see plan_1s_data)
      python -m backtester.studies.daily_fvg_1s_check selftest   (feeds the 1-minute candles through the same code;
                                                                  must give the 1-minute results back exactly)
-> results/.../flat_by_4pm/one_second_check/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_50k_flat_4pm as k50
from backtester.studies.daily_fvg_pullback_entry import CUT, P1_M, P2_M, TICK, ifvg_info, measure, sim, size
from backtester.studies.plan_1s_data import DATA, windows

OUT = Path("results/es_ym_daily_fvg/nq_and_es/either_index/flat_by_4pm/one_second_check")
PATHS = {"NQ": "data/raw/NQ.v.0_ohlcv-1m", "ES": "data/raw/ES.v.0_ohlcv-1m"}


def legs(selftest=False):
    A = k50.load().merge(ifvg_info()[["market", "kind", "fvg_id", "entry", "sgn"]], on=["market", "kind", "fvg_id"],
                         how="left", validate="one_to_one")
    A = A[4 * (A.stop_pts * A.pt + 1.24) <= 3500]
    W, rows, skipped = windows(), [], []
    for m, path in PATHS.items():
        raw = load_bars(path)
        _, off = back_adjust(raw)
        off = pd.Series(np.asarray(off), index=raw.index)
        for w in W[W.market == m].itertuples():
            if selftest:
                b = raw[(raw.index >= w.start_utc) & (raw.index < w.end_utc)]
            else:
                b = pd.read_parquet(DATA / w.file).sort_index()
                b = b[(b.index >= w.start_utc) & (b.index < w.end_utc)]
                assert b.index.is_unique, w.file
            o_ = off.reindex(b.index, method="ffill").to_numpy()
            P = {k: b[k].to_numpy() + o_ for k in ("open", "high", "low", "close")}
            fr = {1: (P["open"], P["high"], P["low"], P["close"]), -1: (-P["open"], -P["low"], -P["high"], -P["close"])}
            ny = b.index.tz_convert("America/New_York").tz_localize(None)
            inst = b["instrument_id"].to_numpy()
            for r in A[(A.market == m) & (A.entry_time >= w.start_ny) & (A.entry_time < w.end_ny)].itertuples():
                f = int(ny.searchsorted(r.entry_time))
                end = (r.entry_time + pd.Timedelta(hours=6)).normalize() + pd.Timedelta(hours=16)
                cap = int(ny.searchsorted(end))
                d, E = int(r.sgn), r.entry
                gap = abs(fr[d][0][f] + TICK - E)
                if gap > 1e-6:
                    skipped.append({"market": m, "entry_time": r.entry_time, "open_differs_pts": gap})
                g1, g2, j1, j2, dd = sim(fr[d], f, cap, E, E - r.stop_pts, E + 0.5 * r.stop_pts, E + 2 * r.stop_pts)
                rows.append({"market": m, "kind": r.kind, "fvg_id": r.fvg_id, "pt": r.pt, "entry_time": r.entry_time,
                             "direction": "long" if d == 1 else "short", "stop_pts": r.stop_pts,
                             "base_stop_pts": r.stop_pts, "better_entry_pts": 0.0,
                             "exit1_time": ny[j1], "exit_time": ny[max(j1, j2)], "leg1_pts": g1, "leg2_pts": g2,
                             "open_dd_pts": dd, "roll1": int(inst[j1] != inst[f]), "roll2": int(inst[j2] != inst[f]),
                             "leg1_1m": r.leg1_pts, "leg2_1m": r.leg2_pts, "dd_1m": r.open_dd_pts,
                             "exit1_1m": r.exit1_time, "exit_1m": r.exit_time, "roll1_1m": r.roll1, "roll2_1m": r.roll2})
    L = pd.DataFrame(rows)
    assert len(L) == len(A), f"{len(L)} of {len(A)} trades replayed"
    return L, pd.DataFrame(skipped)


def run(selftest=False):
    L, diff = legs(selftest)
    one_min = L.assign(leg1_pts=L.leg1_1m, leg2_pts=L.leg2_1m, open_dd_pts=L.dd_1m, exit1_time=L.exit1_1m,
                       exit_time=L.exit_1m, roll1=L.roll1_1m, roll2=L.roll2_1m)
    if selftest:
        for c in ("leg1_pts", "leg2_pts", "open_dd_pts", "roll1", "roll2"):
            assert np.allclose(L[c], one_min[c]), c
        assert (L.exit1_time == one_min.exit1_time).all() and (L.exit_time == one_min.exit_time).all()
        print(f"selftest OK: {len(L)} trades, identical to the 1-minute test")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for acct in ("150k", "50k"):
        for lab, X in (("1-minute test", one_min), ("1-second test", L)):
            T = size(X, acct, False)
            p = T.entry_time < CUT
            rows.append({"account": acct, "data": lab, **measure(T, acct, len(T)),
                         "hit_half_R_pct": round(100 * (T.leg1_pts >= 0.5 * T.stop_pts - 1e-6).mean(), 1),
                         "hit_2R_pct": round(100 * (T.leg2_pts >= 2 * T.stop_pts - 1e-6).mean(), 1),
                         "avg_R_2022_24": round(T[p].R.mean(), 3), "avg_R_2025_26": round(T[~p].R.mean(), 3)})
            T.to_csv(OUT / f"trades_{acct}_{lab[:8].replace('-', '_')}.csv", index=False)
    S = pd.DataFrame(rows).drop(columns=["setups", "filled_pct", "median_better_entry_pts_NQ"])
    S.to_csv(OUT / "summary.csv", index=False)
    L["leg1_change"], L["leg2_change"] = L.leg1_pts - L.leg1_1m, L.leg2_pts - L.leg2_1m
    C = L[(L.leg1_change.abs() > 1e-6) | (L.leg2_change.abs() > 1e-6)]
    C.to_csv(OUT / "trades_that_changed.csv", index=False)
    diff.to_csv(OUT / "entry_price_differences.csv", index=False)
    print(S.T.to_string())
    print(f"{len(C)} of {len(L)} trades changed; {len(diff)} entries where the 1s open differs from the 1m open")
    print(C[["market", "kind", "entry_time", "direction", "stop_pts", "leg1_1m", "leg1_pts", "leg2_1m", "leg2_pts"]].to_string())


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    run("selftest" in sys.argv)
