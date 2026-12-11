"""4H FVG first taps as their OWN strategy (separate from the daily plan), NQ + ES, flat by 4 PM ET.

Setups: first tap of each 4H FVG (4H candles 18-22, 22-02, 02-06, 06-10, 10-14, 14-17 ET; see daily_fvg_4h_taps.py).
Grid:
  entry   1m IFVG or 5m IFVG after the tap, enter at the next 1m open +1 tick
  stop    gap edge | gap edge + 0.1 x daily ATR | swing (extreme from tap to the inversion candle) - 1 tick |
          swing - 0.1 x daily ATR
  exit    all out at 0.5R | all out at 1R | all out at 2R | all out at session H/L (nearest untaken Asia/London/NY
          high or low beyond 0.5R, else 2R) | 1 of 4 at 0.5R + 3 run to 2R with breakeven (the daily plan's exit)
  session session of the tap: each of asia, london, ny_premarket, ny_am, ny_lunch, ny_pm, overnight, all
  min gap size: none, 0.05, 0.1, 0.15, 0.25 x daily ATR (ATR of the last completed day before the gap formed)
Everything flat by 4 PM, no entries 4-6 PM. Target fills need 1 tick through; stop first if both in one minute.
Sizing: 150k account = 4 MNQ + 4 MES, skip risk > $3,500 ($7,500 EOD trailing, $4,500 daily);
        50k safer = 3 MNQ + 2 MES, skip risk > $1,000 ($2,500 / $1,500).
Pick: on Dec 2021-2024 only, the combo with the most $/month on the 150k account that never broke, has avg R > 0
and at least 1 trade per month. Then check it on 2025-2026 (fresh account).
No follower trades (kept simple).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from backtester.studies import daily_fvg_50k_flat_4pm as k50
from backtester.studies import daily_fvg_either_index as ei
from backtester.studies import daily_fvg_flat_by_4pm as f4
from backtester.studies import daily_fvg_mnq_eod as eod
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import daily_fvg_plan_tweaks as pt
from backtester.studies.daily_fvg_first_touch import build_daily, detect_daily_fvgs
from backtester.studies.daily_fvg_timing_liquidity import add_liquidity
from backtester.studies.daily_fvg_gold import _Instrument
from backtester.studies.daily_fvg_ifvg import build_entries

SRC = pt.EI / "flat_by_4pm" / "taps_4h"
OUT = SRC / "standalone"
MK = {"NQ": ("data/raw/NQ.v.0_ohlcv-1m", 2.0), "ES": ("data/raw/ES.v.0_ohlcv-1m", 5.0)}
SESS = ["asia", "london", "ny_premarket", "ny_am", "ny_lunch", "ny_pm"]
STOPS = {"edge": ("far", 0.0), "edge+0.1ATR": ("far", 0.1), "swing": ("swing", None), "swing-0.1ATR": ("swing", 0.1)}
RUNS = {"2R_BE": (2.0, True), "1R": (1.0, False), "2R": (2.0, False), "session": ("session", False)}
EXITS = {"0.5R all": ("2R_BE", "leg1"), "1R all": ("1R", "leg2"), "2R all": ("2R", "leg2"),
         "session H/L all": ("session", "leg2"), "1 of 4 at 0.5R + 2R BE": ("2R_BE", "split")}
SIZES = (0.0, 0.05, 0.1, 0.15, 0.25)
ACCTS = {"150k": (4, 4, 3500, 7500, 4500), "50k safer": (3, 2, 1000, 2500, 1500)}
SPLIT = pd.Timestamp("2025-01-01")
M_PICK = (SPLIT - pd.Timestamp("2021-12-05")).days / 30.44
M_CHECK = (pd.Timestamp("2026-12-04") - SPLIT).days / 30.44


def simulate(out):
    f4._patch_loaders()
    rows = []
    for m, (path, ptv) in MK.items():
        raw = ei.load_bars(path)
        adj, _ = ei.back_adjust(raw)
        daily = build_daily(adj)
        t = pd.read_csv(SRC / f"first_taps_4h_{m.lower()}.csv")
        t["formation_date"] = pd.to_datetime(t.formation_date).dt.date
        with _Instrument(0.25, ptv):
            E, _ = build_entries(adj, daily, t, tfs=[1, 5], multi=[])
            E = E[E.level.isin(["A_1m", "A_5m"])]
            E = add_liquidity(E, adj, daily, detect_daily_fvgs(daily))
            flat = f4._flat_legs(mp.legs)
            for sname, (col, k) in STOPS.items():
                far = E[col] - (k * E.atr if k else 0.0)
                buf = 0.25 if (col == "swing" and not k) else 0.0
                F = E.assign(far=far)
                for rname, (tgt, be) in RUNS.items():
                    fn = f4._sess_target if tgt == "session" else (lambda fr, E_, d, k_=tgt: E_ + k_ * d)
                    for lvl, g in F.groupby("level"):
                        L = flat(adj, raw, g, buf=buf, runner=fn, breakeven=be)
                        if not len(L):
                            continue
                        L = L.merge(g[["fvg_id", "direction", "size_pts", "atr"]], on="fvg_id")
                        rows.append(L.assign(market=m, pt=ptv, entry=lvl, stop=sname, run=rname))
                print(m, sname, flush=True)
    A = pd.concat(rows, ignore_index=True)
    for c in ("entry_time", "exit1_time", "exit_time"):
        A[c] = pd.to_datetime(A[c])
    A["gap_atr"] = A.size_pts / A.atr
    A.to_pickle(out / "all_legs.pkl")
    return A


def trades(A, entry, stop, exit_, acct, sess=None, min_size=0.0):
    run, mode = EXITS[exit_]
    n_nq, n_es, cap = ACCTS[acct][:3]
    T = A[(A.entry == entry) & (A.stop == stop) & (A.run == run) & (A.gap_atr >= min_size)]
    if sess == "overnight":
        T = T[T.touch_session.isin(SESS[:3])]
    elif sess in SESS:
        T = T[T.touch_session == sess]
    c = mp.COMM_RT
    n = np.where(T.market == "NQ", n_nq, n_es)
    k1 = {"leg1": n, "leg2": 0 * n, "split": np.floor(0.25 * n + 0.5).astype(int)}[mode]
    leg1 = T.leg1_pts * T.pt - c - T.roll1 * (c + 0.5)
    leg2 = T.leg2_pts * T.pt - c - T.roll2 * (c + 0.5)
    S = T.assign(micros=n, risk_usd=n * (T.stop_pts * T.pt + c), pnl_usd=k1 * leg1 + (n - k1) * leg2)
    if mode == "leg1":
        S = S.assign(exit_time=S.exit1_time)
    S = S[S.risk_usd <= cap].copy()
    S["R"] = S.pnl_usd / S.risk_usd
    return S.sort_values("exit_time")


def quick(S, acct, months):
    if len(S) == 0:
        return {"tpm": 0, "green": np.nan, "R": np.nan, "usd_pm": 0, "dip": 0, "breaks": 0}
    ml, dl = ACCTS[acct][3:]
    a = eod.account_eod(S, daily_limit=True, count_open=True, max_loss=ml, daily=dl, goal=1e12)
    return {"tpm": round(len(S) / months, 1), "green": round(100 * (S.pnl_usd > 0).mean()), "R": round(S.R.mean(), 3),
            "usd_pm": round(a["net_usd"] / months), "dip": a["worst_drawdown_usd"], "breaks": a["account_breaks"]}


def run(out_dir=OUT, resim=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "all_legs.pkl"
    A = pd.read_pickle(f) if f.exists() and not resim else simulate(out)
    rows = []
    for entry in ("A_1m", "A_5m"):
        for stop in STOPS:
            for ex in EXITS:
                for sess in SESS + ["overnight", "all"]:
                    for ms in SIZES:
                        S = trades(A, entry, stop, ex, "150k", sess, ms)
                        p, c = S[S.entry_time < SPLIT], S[S.entry_time >= SPLIT]
                        r = {"entry": entry[2:], "stop": stop, "exit": ex, "session": sess, "min_gap_atr": ms}
                        r.update({f"pick_{k}": v for k, v in quick(p, "150k", M_PICK).items()})
                        r.update({f"check_{k}": v for k, v in quick(c, "150k", M_CHECK).items()})
                        rows.append(r)
        print("grid", entry, flush=True)
    G = pd.DataFrame(rows)
    ok = (G.pick_breaks == 0) & (G.pick_R > 0) & (G.pick_tpm >= 1)
    G["pick_rank"] = G.pick_usd_pm.where(ok).rank(ascending=False, method="min")
    G = G.sort_values(["pick_rank", "pick_usd_pm"], ascending=[True, False])
    G.to_csv(out / "grid_all.csv", index=False)
    # full reports for the top 5 picks, both accounts
    det = []
    for _, r in G.head(5).iterrows():
        for acct in ACCTS:
            S = trades(A, "A_" + r.entry, r.stop, r.exit, acct, r.session, r.min_gap_atr)
            ml, dl = ACCTS[acct][3:]
            k50.MAX_LOSS, k50.DAILY, k50.GOAL = ml, dl, (7500.0 if acct == "150k" else 1500.0)
            s = k50.summary(f"{r.entry} IFVG | {r.stop} | {r.exit} | {r.session} | gap >= {r.min_gap_atr} ATR", S, 59.9)
            pq, cq = quick(S[S.entry_time < SPLIT], acct, M_PICK), quick(S[S.entry_time >= SPLIT], acct, M_CHECK)
            det.append({"account": acct, **{k: s[k] for k in ("plan", "trades_per_month", "green_pct", "usd_per_month",
                        "worst_dip_usd", "worst_month_usd", "breaks", "years_green", "longest_losing_streak")},
                        "avg_R": round(S.R.mean(), 3), "pick_usd_pm": pq["usd_pm"], "pick_breaks": pq["breaks"],
                        "check_usd_pm": cq["usd_pm"], "check_R": cq["R"], "check_breaks": cq["breaks"]})
    k50.MAX_LOSS, k50.DAILY, k50.GOAL = 2500.0, 1500.0, 1500.0
    # how many combos are positive in both periods (robustness)
    both = G[(G.pick_R > 0) & (G.check_R > 0) & (G.pick_tpm >= 1)]
    tabs = {"top5_full_reports": pd.DataFrame(det), "grid_top30": G.head(30),
            "positive_in_both_periods": pd.DataFrame([{"combos": len(G), "positive_R_both_periods_1plus_per_month": len(both),
                                                       "of_which_no_breaks_either": int(((both.pick_breaks == 0) & (both.check_breaks == 0)).sum())}]),
            "best_by_session": G[ok].groupby("session").head(1)}
    pt._write(out, "4H gap taps as their own strategy", __doc__, tabs)
    return tabs


if __name__ == "__main__":
    pd.set_option("display.width", 400)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 90)
    for k, t in run(resim="resim" in sys.argv).items():
        print(f"\n== {k} ==")
        print(t.to_string(index=False))
