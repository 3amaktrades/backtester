"""The flat-by-4 PM NQ + ES plan sized for a 50k prop account.

Account (assumed, not yet confirmed by the user): $2,500 max loss trailing END OF DAY (never locks; open-trade
drawdown counted), $1,500 daily loss limit (trading stops for the day and the open trade is flattened there).
Buffer goal: +$1,500 above the start (the profit needed before a payout is safe).

Trades: the adopted plan, flat by 4 PM ET (see daily_fvg_flat_by_4pm.py): overnight first taps of NQ and ES daily
FVGs + follower trades, 1m IFVG, stop at the gap edge, part sold at 0.5R, stop to breakeven, runner 2R, everything
closed by 4 PM.

Sizing grid:
  NQ micros (MNQ, $2/pt): 1-4          ES micros (MES, $5/pt): 0-4
  sold at 0.5R: none, 1/4, 1/2, 3/4, all (rounded to whole micros, per market; 1 micro cannot be split)
  skip a trade when its risk is above: $500, $750, $1,000, $1,250, $1,500
Reported per sizing:
  whole 5 years as one account (a new account starts after each break): $/month, % green, worst dip, breaks;
  fresh-account test: start a new 50k on the first trade of every month (60 starts) and run until it is either
  +$1,500 (buffer reached) or broken -> % of starts that break first, median days to +$1,500.
Out-of-sample: pick the sizing on Dec 2021-2024 only, check it on 2025-2026.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.studies import daily_fvg_mnq_eod as eod
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import daily_fvg_plan_tweaks as pt
from backtester.studies.daily_fvg_first_touch import _md
from backtester.studies.daily_fvg_gold import _streak

SRC = pt.EI / "flat_by_4pm" / "all_trades_all_targets_uncapped.csv"
OUT = pt.EI / "flat_by_4pm" / "account_50k"
MAX_LOSS, DAILY, GOAL = 2500.0, 1500.0, 1500.0
FRACS = {0: "none", 0.25: "1/4", 0.5: "1/2", 0.75: "3/4", 1: "all"}
CAPS = (500, 750, 1000, 1250, 1500)
SPLIT = pd.Timestamp("2025-01-01")


def load():
    A = pd.read_csv(SRC, parse_dates=["entry_time", "exit1_time", "exit_time"])
    return A[(A.target == "2R") & A.breakeven].reset_index(drop=True)


def size(A, n_nq, n_es, frac, cap):
    n = np.where(A.market == "NQ", n_nq, n_es)
    k1 = np.floor(frac * n + 0.5).astype(int)
    c = mp.COMM_RT
    leg1 = A.leg1_pts * A.pt - c - A.roll1 * (c + 0.5)
    leg2 = A.leg2_pts * A.pt - c - A.roll2 * (c + 0.5)
    T = A.assign(micros=n, k1=k1, risk_usd=n * (A.stop_pts * A.pt + c),
                 pnl_usd=(k1 * leg1 + (n - k1) * leg2).round(2))
    T["exit_time"] = np.where(k1 == n, T.exit1_time, T.exit_time)
    T["exit_time"] = pd.to_datetime(T.exit_time)
    T = T[(n > 0) & (T.risk_usd <= cap)].copy()
    T["R"] = T.pnl_usd / T.risk_usd
    return T.sort_values("exit_time").reset_index(drop=True)


def fresh_starts(T):
    """Start a new account on the first trade of each month; does it reach +GOAL or break first?"""
    T = T.sort_values("exit_time").reset_index(drop=True)
    firsts = T.groupby(T.entry_time.dt.to_period("M")).head(1).index
    out = []
    for i in firsts:
        bal = peak = 0.0
        day, day_pnl, stopped, res, days = None, 0.0, False, "neither", None
        for r in T.iloc[i:].itertuples(index=False):
            d = eod.trading_day(r.exit_time)
            if d != day:
                if day is not None:
                    peak = max(peak, bal)
                day, day_pnl, stopped = d, 0.0, False
            if stopped:
                continue
            pnl = r.pnl_usd
            open_loss = r.open_dd_pts * r.pt * r.micros + mp.COMM_RT * r.micros
            if day_pnl - open_loss <= -DAILY:
                pnl, open_loss, stopped = -DAILY - day_pnl, DAILY + day_pnl, True
            if min(bal - open_loss, bal + pnl) <= peak - MAX_LOSS:
                res, days = "broke", (r.exit_time - T.entry_time.iloc[i]).days
                break
            bal += pnl
            day_pnl += pnl
            if bal >= GOAL:
                res, days = "buffer", (r.exit_time - T.entry_time.iloc[i]).days
                break
        out.append((res, days))
    o = pd.DataFrame(out, columns=["res", "days"])
    done = o[o.res != "neither"]
    return {"starts": len(o), "pct_reach_buffer_first": round(100 * (o.res == "buffer").mean(), 0),
            "pct_break_first": round(100 * (o.res == "broke").mean(), 0),
            "median_days_to_buffer": None if (o.res == "buffer").sum() == 0 else int(o[o.res == "buffer"].days.median())}


def summary(name, T, span_m):
    a = eod.account_eod(T, daily_limit=True, count_open=True, max_loss=MAX_LOSS, daily=DAILY, goal=GOAL)
    m = T.groupby(T.exit_time.dt.to_period("M")).pnl_usd.sum()
    y = T.groupby(T.exit_time.dt.year).pnl_usd.sum()
    return {"plan": name, "trades": len(T), "trades_per_month": round(len(T) / span_m, 1),
            "green_pct": round(100 * (T.pnl_usd > 0).mean(), 1), "usd_per_month": round(a["net_usd"] / span_m, 0),
            "worst_dip_usd": a["worst_drawdown_usd"], "worst_month_usd": round(m.min(), 0) if len(m) else 0,
            "breaks": a["account_breaks"], "daily_limit_hits": a["daily_limit_hits"],
            "longest_losing_streak": _streak(T.pnl_usd), "years_green": f"{int((y > 0).sum())}/{len(y)}",
            "biggest_risk_usd": round(T.risk_usd.max(), 0), **fresh_starts(T),
            **{f"usd_{k}": round(v, 0) for k, v in y.items()}}


def label(n_nq, n_es, frac, cap):
    return f"{n_nq} MNQ + {n_es} MES | sell {FRACS[frac]} at 0.5R | max risk ${cap:,}"


def run(out_dir=OUT):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    A = load()
    span = {"full": (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44,
            "pick": (SPLIT - pd.Timestamp("2021-12-05")).days / 30.44,
            "check": (pd.Timestamp("2026-12-04") - SPLIT).days / 30.44}
    rows, seen = [], set()
    for n_nq in (1, 2, 3, 4):
        for n_es in (0, 1, 2, 3, 4):
            for frac in FRACS:
                key0 = (int(np.floor(frac * n_nq + 0.5)), int(np.floor(frac * n_es + 0.5)))
                for cap in CAPS:
                    key = (n_nq, n_es, *key0, cap)
                    if key in seen:
                        continue
                    seen.add(key)
                    T = size(A, n_nq, n_es, frac, cap)
                    if len(T) < 30:
                        continue
                    r = {"nq_micros": n_nq, "es_micros": n_es, "sold_at_half_R": FRACS[frac], "max_risk_usd": cap}
                    for p, g in (("full", T), ("pick", T[T.entry_time < SPLIT]), ("check", T[T.entry_time >= SPLIT])):
                        s = summary("", g, span[p])
                        r.update({f"{p}_{k}": v for k, v in s.items() if k != "plan" and not k.startswith("usd_2")})
                    rows.append({"plan": label(n_nq, n_es, frac, cap), **r})
    G = pd.DataFrame(rows)
    G.to_csv(out / "grid_all.csv", index=False)
    ok = (G.pick_breaks == 0) & (G.pick_green_pct >= 70)
    G["pick_rank"] = G.pick_usd_per_month.where(ok).rank(ascending=False, method="min")
    G["check_rank"] = G.check_usd_per_month.rank(ascending=False, method="min")
    G = G.sort_values(["pick_rank", "pick_usd_per_month"], ascending=[True, False])
    best = G.iloc[0]
    # safest: highest share of fresh starts reaching the buffer first in the pick period (70%+ green)
    safe = G[(G.pick_green_pct >= 70)].sort_values(["pick_pct_reach_buffer_first", "pick_usd_per_month"],
                                                   ascending=False).iloc[0]
    head = []
    for lab, (nq, es, fr, cap) in {"same as 150k plan scaled: 1 MNQ + 1 MES, all at 0.5R": (1, 1, 1, 1500),
                                   "2 MNQ + 2 MES, 1/2 at 0.5R, max $1,500": (2, 2, 0.5, 1500),
                                   "PICKED on 2022-24 (most $, no break, 70%+ green)": (
                                       best.nq_micros, best.es_micros, {v: k for k, v in FRACS.items()}[best.sold_at_half_R], best.max_risk_usd),
                                   "SAFEST on 2022-24 (most starts reach +$1,500 first)": (
                                       safe.nq_micros, safe.es_micros, {v: k for k, v in FRACS.items()}[safe.sold_at_half_R], safe.max_risk_usd)}.items():
        T = size(A, int(nq), int(es), fr, int(cap))
        head.append(summary(f"{lab}: {label(int(nq), int(es), fr, int(cap))}", T, span["full"]))
        T.to_csv(out / f"trades_{len(head)}.csv", index=False)
    cols = ["plan", "nq_micros", "es_micros", "sold_at_half_R", "max_risk_usd"] + \
           [f"{p}_{k}" for p in ("pick", "check") for k in ("green_pct", "usd_per_month", "worst_dip_usd", "breaks",
                                                          "pct_break_first", "median_days_to_buffer")] + \
           ["full_usd_per_month", "full_breaks", "pick_rank", "check_rank"]
    tabs = {"headline_full_5_years": pd.DataFrame(head),
            "out_of_sample_top20": G[cols].head(20),
            "safest_top20": G[G.pick_green_pct >= 70].sort_values(["pick_pct_reach_buffer_first", "pick_usd_per_month"],
                                                                 ascending=False)[cols + ["pick_pct_reach_buffer_first",
                                                                                          "check_pct_reach_buffer_first"]].head(20)}
    pt._write(out, "Flat-by-4 PM NQ + ES plan on a 50k account", __doc__, tabs)
    return tabs


if __name__ == "__main__":
    pd.set_option("display.width", 400)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.max_colwidth", 90)
    for k, t in run().items():
        print(f"\n== {k} ==")
        print(t.to_string(index=False))
