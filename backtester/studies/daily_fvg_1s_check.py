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
                             "direction": "long" if d == 1 else "short", "stop_pts": r.stop_pts, "E": E,
                             "base_stop_pts": r.stop_pts, "better_entry_pts": 0.0,
                             "exit1_time": ny[j1], "exit_time": ny[max(j1, j2)], "leg1_pts": g1, "leg2_pts": g2,
                             "open_dd_pts": dd, "roll1": int(inst[j1] != inst[f]), "roll2": int(inst[j2] != inst[f]),
                             "leg1_1m": r.leg1_pts, "leg2_1m": r.leg2_pts, "dd_1m": r.open_dd_pts,
                             "exit1_1m": r.exit1_time, "exit_1m": r.exit_time, "roll1_1m": r.roll1, "roll2_1m": r.roll2})
    L = pd.DataFrame(rows)
    assert len(L) == len(A), f"{len(L)} of {len(A)} trades replayed"
    return L, pd.DataFrame(skipped)


PLANS = [("50k", "4 MNQ + 3 MES", 4, 3, 0.5, 1500), ("50k", "safer 3 + 2", 3, 2, 0.25, 1000),
         ("100k", "safer 12 + 4", 12, 4, 0.25, 2000), ("100k", "middle 7 + 4", 7, 4, 0.5, 2500),
         ("150k", "current 4 + 4", 4, 4, 0.25, 3500),
         ("300k", "safer 36 + 12", 36, 12, 0.25, 6000), ("300k", "middle 21 + 12", 21, 12, 0.5, 7500),
         ("450k", "safer 54 + 22", 54, 22, 0.25, 9000), ("450k", "middle 31 + 18", 31, 18, 0.5, 11250)]


def accounts_1s(L):
    """Account check with NQ + ES open losses added up SECOND by second (same rules as daily_fvg_more_accounts)."""
    from backtester.studies.daily_fvg_more_accounts import ACCTS, account
    c = 1.24
    L = L.reset_index(drop=True)
    L["day"] = (L.entry_time + pd.Timedelta(hours=6)).dt.normalize()
    net1 = (L.leg1_pts * L.pt - c - L.roll1 * (c + 0.5)).to_numpy()
    net2 = (L.leg2_pts * L.pt - c - L.roll2 * (c + 0.5)).to_numpy()
    r1, nq = (L.stop_pts * L.pt + c).to_numpy(), (L.market == "NQ").to_numpy()
    W, off = windows(), {}
    for m, path in PATHS.items():
        raw = load_bars(path)
        off[m] = pd.Series(np.asarray(back_adjust(raw)[1]), index=raw.index)
    sizes = []
    for _, _, a, b, fr, cap in PLANS:
        n = np.where(nq, a, b)
        n = np.where(n * r1 <= cap, n, 0)
        sizes.append((n, np.floor(fr * n + 0.5).astype(int)))
    days, close, worst = [], [], []
    for day, g in L.groupby("day"):
        t0 = g.entry_time.min()
        N = int((day + pd.Timedelta(hours=16) - t0).total_seconds())
        tot = np.zeros((len(PLANS), N))
        for r in g.itertuples():
            i = r.Index
            w = W[(W.market == r.market) & (W.start_ny <= r.entry_time) & (W.end_ny > r.entry_time)].iloc[0]
            b = pd.read_parquet(DATA / w.file).sort_index()
            o_ = off[r.market].reindex(b.index, method="ffill").to_numpy()
            ny = b.index.tz_convert("America/New_York").tz_localize(None)
            sec = ((ny - t0) / pd.Timedelta(seconds=1)).to_numpy().astype(int)
            s0, x1, x2 = (int((t - t0).total_seconds()) for t in (r.entry_time, r.exit1_time, r.exit_time))
            ok = (sec >= s0) & (sec < N)
            sg = 1 if r.direction == "long" else -1
            lo = ((b.low if sg == 1 else b.high).to_numpy() + o_) * sg - r.E
            cl = (b.close.to_numpy() + o_) * sg - r.E
            at = np.searchsorted(sec[ok], np.arange(s0, N), side="right") - 1
            k = np.arange(s0, N)
            mark = cl[ok][at]
            pr = sec[ok][at] == k
            mark[pr] = lo[ok][at][pr]
            m1 = np.maximum(mark, -(r.stop_pts + TICK))
            m2 = np.where(k > x1, np.maximum(mark, -TICK), m1)
            v1 = np.where(k < x1, m1 * r.pt - c, net1[i])
            v2 = np.where(k < x2, m2 * r.pt - c, net2[i])
            for q, (n, k1) in enumerate(sizes):
                if n[i]:
                    tot[q, s0:] += k1[i] * v1 + (n[i] - k1[i]) * v2
        days.append(day)
        worst.append(np.minimum(tot.min(1), 0))
        close.append([sum(k1[i] * net1[i] + (n[i] - k1[i]) * net2[i] for i in g.index) for n, k1 in sizes])
    close, worst = np.array(close), np.array(worst)
    rows = []
    for q, (acct, lab, *_x) in enumerate(PLANS):
        ml, dl, _ = ACCTS[acct]
        net, dip, br, hits = account(close[:, q], worst[:, q], ml, dl)
        n, k1 = sizes[q]
        pnl = (k1 * net1 + (n - k1) * net2)[n > 0]
        rows.append({"account": acct, "plan": lab, "trades": len(pnl), "green_pct": round(100 * (pnl > 0).mean(), 1),
                     "usd_per_month": round(net / (P1_M + P2_M)), "worst_dip_usd": round(dip), "max_loss": ml, "breaks": br,
                     "daily_limit_days": hits})
    return pd.DataFrame(rows)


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
    S = S.drop(columns="worst_dip_usd")      # trade-by-trade dip; the second-by-second table below replaces it
    S.to_csv(OUT / "summary.csv", index=False)
    X = accounts_1s(L)
    X.to_csv(OUT / "accounts_second_by_second.csv", index=False)
    print(X.to_string(index=False))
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
