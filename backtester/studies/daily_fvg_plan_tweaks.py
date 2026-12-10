"""Tweaks to the adopted NQ + ES plan, tested one at a time against the baseline.

Baseline (adopted 2026-12-10): NQ + ES daily FVG first taps, overnight only (Asia, London, NY pre-market 7:00-9:30),
1m IFVG -> enter at the next 1m open, stop at the gap edge, half off at 0.5R, then stop to breakeven, runner to 2R.
4 MNQ + 4 MES on one 150k account ($7,500 EOD trailing max loss, $4,500 daily), skip trades risking > $3,500.
Follower trades: when one index first-taps its gap and the other has no own tap, the other is traded on its own 1m
IFVG with the "matched" stop. Baseline trades = runner_rules/trades_2R_plus_breakeven.csv (378 trades).

Tests (run one by one: `python -m backtester.studies.daily_fvg_plan_tweaks a|b|c|d`):
  a  skip stacked ES gaps (another same-direction daily gap within 0.5 x daily range, see daily_fvg_stacked.py)
  b  skip FOMC / CPI / NFP days (trading day of the entry; Asia evening entries count for the next day)
  c  time exit for the runner
  d  out-of-sample: pick rules on 2022-2024, check them on 2025-2026
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies.daily_fvg_first_touch import _md

EI = Path("results/es_ym_daily_fvg/nq_and_es/either_index")
BASE = EI / "runner_rules" / "trades_2R_plus_breakeven.csv"
OUT = EI / "plan_tweaks"
STACK = Path("results/nq_es_stacked_gaps")
SPAN_M = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44
COLS = ["plan", "trades", "trades_per_month", "green_pct", "avg_R", "usd_per_month", "worst_dip_usd",
        "worst_month_usd", "account_breaks", "years_green", "green_months_pct", "longest_losing_streak",
        "usd_2022", "usd_2023", "usd_2024", "usd_2025", "usd_2026"]


def load_base(path=BASE):
    T = pd.read_csv(path, parse_dates=["entry_time", "exit1_time", "exit_time"])
    T["kind"] = T.follower_rule.fillna("").map(lambda x: "follower" if x else "own")
    T["trade_day"] = (T.entry_time + pd.Timedelta(hours=6)).dt.normalize()
    return T


def row(name, T, span_m=SPAN_M):
    r = ne.account_row(name, T, span_m)
    y = T.groupby(T.exit_time.dt.year).pnl_usd.sum()
    r.update({"avg_R": round(T.R.mean(), 3), "years_green": f"{int((y > 0).sum())}/{len(y)}"})
    return r


def group_stats(name, g):
    y = g.groupby(g.exit_time.dt.year).pnl_usd.sum()
    return {"group": name, "trades": len(g), "green_pct": round(100 * (g.pnl_usd > 0).mean(), 0) if len(g) else None,
            "avg_R": round(g.R.mean(), 3) if len(g) else None, "usd_total": round(g.pnl_usd.sum(), 0),
            "years_green": f"{int((y > 0).sum())}/{len(y)}"}


def _write(out, title, doc, tabs):
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write(f"# {title}\n\n```\n{doc}```\n\n")
        for k, t in tabs.items():
            t.to_csv(out / f"{k}.csv", index=False)
            fh.write(f"## {k}\n\n{_md(t)}\n\n")


# ---------------------------------------------------------------- (a) stacked ES gaps
A_DOC = """Skip stacked ES gaps.
An ES gap is "stacked" when, at its first tap, another same-direction daily gap sits within 0.5 x daily range of it:
  top of stack    = an untouched gap further on (behind it);
  deeper in stack = a gap in front of it was first tapped in the 14 days before.
Only ES's OWN first-tap trades are labelled (a follower ES trade has no ES gap of its own).
Variant "+ no NQ follower" also drops NQ follower trades that were triggered by a stacked ES gap.
"""


def test_a(out=OUT / "a_skip_stacked_es_gaps"):
    T = load_base()
    es_st = pd.read_csv(STACK / "es_first_taps_stack.csv", usecols=["fvg_id", "stack"]).rename(columns={"stack": "es_stack"})
    T = T.merge(es_st, on="fvg_id", how="left")
    # es_stack is only meaningful for ES own trades and NQ followers led by ES (fvg_id = ES gap there)
    T["es_stack"] = T.es_stack.where(((T.market == "ES") & (T.kind == "own")) | ((T.market == "NQ") & (T.kind == "follower")))
    es_own = (T.market == "ES") & (T.kind == "own")
    nq_fol = (T.market == "NQ") & (T.kind == "follower")
    stacked = T.es_stack.isin(["top of stack", "deeper in stack"])
    plans = {"baseline (2R + breakeven)": T,
             "skip all stacked ES gaps": T[~(es_own & stacked)],
             "skip stacked ES gaps + no NQ follower from them": T[~((es_own | nq_fol) & stacked)],
             "skip only 'top of stack' ES gaps": T[~(es_own & (T.es_stack == "top of stack"))],
             "skip only 'deeper in stack' ES gaps": T[~(es_own & (T.es_stack == "deeper in stack"))]}
    acct = pd.DataFrame([row(k, v) for k, v in plans.items()])[COLS]
    groups = pd.DataFrame([group_stats(f"ES own trades: {s}", T[es_own & (T.es_stack == s)])
                           for s in ("alone", "top of stack", "deeper in stack")]
                          + [group_stats(f"NQ follower (ES led): {s}", T[nq_fol & (T.es_stack == s)])
                             for s in ("alone", "top of stack", "deeper in stack")])
    tabs = {"one_150k_account": acct, "trade_groups": groups}
    _write(out, "Test (a): skip stacked ES gaps", A_DOC, tabs)
    T.to_csv(out / "baseline_trades_with_es_stack.csv", index=False)
    return tabs


# ---------------------------------------------------------------- (b) news days
EVENTS = Path("backtester/studies/data/us_high_impact_events.csv")
B_DOC = """Skip FOMC, CPI and NFP days (each on its own, and all together).
A trade is "on" an event day when its trading day is that date. The trading day starts at 6 PM ET the evening
before, so an Asia entry at 8 PM on Tuesday counts as Wednesday. CPI and NFP come out at 8:30 AM ET (inside the
pre-market window), FOMC at 2 PM ET (after our entry window, but runners can still be open).
Dates: BLS CPI / Employment Situation archives and the Fed FOMC calendar (us_high_impact_events.csv).
"""


def test_b(out=OUT / "b_skip_news_days"):
    T = load_base()
    ev = pd.read_csv(EVENTS, comment="#", parse_dates=["date"])
    for e in ("FOMC", "CPI", "NFP"):
        T[f"on_{e}"] = T.trade_day.isin(set(ev[ev.event == e].date))
    T["on_any"] = T[["on_FOMC", "on_CPI", "on_NFP"]].any(axis=1)
    plans = {"baseline (2R + breakeven)": T, "skip FOMC days": T[~T.on_FOMC], "skip CPI days": T[~T.on_CPI],
             "skip NFP days": T[~T.on_NFP], "skip all three": T[~T.on_any]}
    acct = pd.DataFrame([row(k, v) for k, v in plans.items()])[COLS]
    groups = pd.DataFrame([group_stats(f"trades on {e} days", T[T[f"on_{e}"]]) for e in ("FOMC", "CPI", "NFP", "any")]
                          + [group_stats("trades on normal days", T[~T.on_any])])
    tabs = {"one_150k_account": acct, "trade_groups": groups}
    _write(out, "Test (b): skip FOMC, CPI and NFP days", B_DOC, tabs)
    T[T.on_any].to_csv(out / "trades_on_news_days.csv", index=False)
    return tabs


# ---------------------------------------------------------------- (c) time exit
C_DOC = """Time exit: close whatever is still open at a set New York time instead of holding up to 20 trading days.
The clock time used is the NEXT one after the entry, on a weekday (Asia entry Monday 8 PM + "4 PM" -> Tuesday
4 PM; an entry at 10:15 AM with a 9:30 exit -> 9:30 the next weekday). Exit price = close of the last 1m bar
before that time. Everything else is unchanged: half at 0.5R, stop to breakeven, runner 2R.
If 0.5R has not been reached by the exit time, the whole position closes at that time.
"""
TIME_RULES = {"no time exit (baseline, up to 20 days)": None, "9:30 AM (NY open)": ("09:30", 1),
              "10:00 AM": ("10:00", 1), "11:00 AM": ("11:00", 1), "12:00 noon": ("12:00", 1),
              "4:00 PM (same-day close)": ("16:00", 1), "4:00 PM the next day": ("16:00", 2)}


def _next_clock(entry_ny, hhmm, nth):
    h, m = map(int, hhmm.split(":"))
    t, seen = entry_ny.normalize() + pd.Timedelta(hours=h, minutes=m), 0
    if t <= entry_ny:
        t += pd.Timedelta(days=1)
    while True:
        if t.weekday() < 5:
            seen += 1
            if seen == nth:
                return t
        t += pd.Timedelta(days=1)


def _timed_legs(orig, rule):
    def legs(adj, raw, fills, *a, **kw):
        if rule is None or len(fills) == 0:
            return orig(adj, raw, fills, *a, **kw)
        idx = adj.index
        caps = []
        for fb, cap in zip(fills.fill_bar.to_numpy(), fills.cap.to_numpy()):
            e = idx[fb].tz_convert("America/New_York")
            cut = _next_clock(e.tz_localize(None), *rule).tz_localize("America/New_York").tz_convert("UTC")
            caps.append(max(min(int(cap), int(idx.searchsorted(cut))), fb + 1))
        return orig(adj, raw, fills.assign(cap=caps), *a, **kw)
    return legs


def test_c(out=OUT / "c_time_exit"):
    from functools import lru_cache
    from backtester.data import rolls, store
    from backtester.studies import daily_fvg_either_index as ei
    from backtester.studies import daily_fvg_mnq_prop as mp
    from backtester.studies import daily_fvg_runner_be as rb

    lb, ba = lru_cache(None)(store.load_bars), {}

    def back_adj(raw):
        if id(raw) not in ba:
            ba[id(raw)] = rolls.back_adjust(raw)
        return ba[id(raw)]
    for mod in (rb, ei):
        mod.load_bars, mod.back_adjust = lb, back_adj
    out.mkdir(parents=True, exist_ok=True)
    nq = ne._load(ne.NQ_T, ne.NQ_E, "NQ", 2.0)
    es = ne._load(ne.ES_DIR / "trades_overnight_4_mes.csv", ne.ES_DIR / "entries.csv", "ES", 5.0)
    lead = {"NQ": ei.leader_taps(nq, ne.NQ_E, "S2"), "ES": ei.leader_taps(es, ne.ES_DIR / "entries.csv", "A_1m")}
    orig, rows, hit = mp.legs, [], []
    for i, (name, rule) in enumerate(TIME_RULES.items()):
        mp.legs = _timed_legs(orig, rule)
        try:
            parts = [rb.normal_trades("NQ", set(nq.fvg_id), 2.0, True), rb.normal_trades("ES", set(es.fvg_id), 2.0, True)]
            mp.legs = _timed_legs(lambda *a, **kw: orig(*a, **{"breakeven": True, **kw}), rule)
            for leader, fol in (("NQ", "ES"), ("ES", "NQ")):
                parts.append(ei.follower_trades(lead[leader], lead[fol], fol)[0]["matched"])
        finally:
            mp.legs = orig
        T = pd.concat(parts)
        T.to_csv(out / f"trades_{i}_{name.split(' (')[0].replace(' ', '_').replace(':', '')}.csv", index=False)
        rows.append(row(name, T))
        at_target = T.leg2_pts >= 2 * T.stop_pts - 0.01
        stopped = T.leg2_pts <= 0.01
        hit.append({"plan": name, "runner_hit_2R_pct": round(100 * at_target.mean(), 0),
                    "runner_stopped_at_breakeven_or_worse_pct": round(100 * stopped.mean(), 0),
                    "runner_closed_by_time_pct": round(100 * (~at_target & ~stopped).mean(), 0),
                    "avg_hours_in_trade": round((T.exit_time - T.entry_time).dt.total_seconds().mean() / 3600, 1)})
    tabs = {"one_150k_account": pd.DataFrame(rows)[COLS], "how_runners_ended": pd.DataFrame(hit)}
    _write(out, "Test (c): time exit for the runner", C_DOC, tabs)
    return tabs


# ---------------------------------------------------------------- (d) out-of-sample
D_DOC = """Out-of-sample check. Split by entry date:
  pick period  = Dec 2021 - Dec 2024 (the rules are chosen here only)
  check period = Jan 2025 - Dec 2026 (never looked at when choosing)
Each period is run as its own fresh 150k account (same rules: $7,500 EOD trailing, $4,500 daily).
Part 1 (each_choice): every rule choice made so far, shown in both periods. A choice "holds" when the option that
  wins in the pick period also wins in the check period.
Part 2 (grid): 320 rule combinations = runner (2R/3R, breakeven or not) x followers (yes/no) x max risk
  ($1,000/$1,500/$2,000/$2,500/$3,500) x stacked ES gaps (trade/skip) x news days (trade/skip FOMC/skip CPI/skip all).
  The combo with the most $/month in the pick period that never broke the account is "picked"; then we look at
  how it did in the check period, and where the baseline ranks.
"""
SPLIT = pd.Timestamp("2025-01-01")
D_SPAN = {"pick": (SPLIT - pd.Timestamp("2021-12-05")).days / 30.44,
          "check": (pd.Timestamp("2026-12-04") - SPLIT).days / 30.44}
RUNNER_FILES = {"2R + BE": "2R_plus_breakeven", "3R + BE": "3R_plus_breakeven",
                "2R no BE": "2R_no_breakeven", "3R no BE": "3R_no_breakeven"}


def _periods(name, T):
    out = {"plan": name}
    for p, g in (("pick", T[T.entry_time < SPLIT]), ("check", T[T.entry_time >= SPLIT])):
        r = ne.account_row(name, g, D_SPAN[p])
        out.update({f"{p}_trades_per_month": r["trades_per_month"], f"{p}_green_pct": r["green_pct"],
                    f"{p}_usd_per_month": r["usd_per_month"], f"{p}_worst_dip_usd": r["worst_dip_usd"],
                    f"{p}_worst_month_usd": r["worst_month_usd"], f"{p}_breaks": r["account_breaks"]})
    return out


def _labels(T):
    es_st = pd.read_csv(STACK / "es_first_taps_stack.csv", usecols=["fvg_id", "stack"]).rename(columns={"stack": "es_stack"})
    T = T.merge(es_st, on="fvg_id", how="left")
    T["stacked_es"] = (T.market == "ES") & (T.kind == "own") & T.es_stack.isin(["top of stack", "deeper in stack"])
    ev = pd.read_csv(EVENTS, comment="#", parse_dates=["date"])
    for e in ("FOMC", "CPI", "NFP"):
        T[f"on_{e}"] = T.trade_day.isin(set(ev[ev.event == e].date))
    return T


def test_d(out=OUT / "d_out_of_sample"):
    out.mkdir(parents=True, exist_ok=True)
    R = {k: _labels(load_base(EI / "runner_rules" / f"trades_{v}.csv")) for k, v in RUNNER_FILES.items()}
    B = R["2R + BE"]
    own = B[B.kind == "own"]
    any_sess = pd.concat([ne._load(EI / "nq_all_taps_4_mnq.csv", ne.NQ_E, "NQ", 2.0),
                          ne._load(ne.ES_DIR / "trades_all_taps_4_mes.csv", ne.ES_DIR / "entries.csv", "ES", 5.0)])
    tc = {p.stem: pd.read_csv(p, parse_dates=["entry_time", "exit_time"]) for p in (OUT / "c_time_exit").glob("trades_*.csv")}
    news = {"trade all news days": None, "skip FOMC": ["on_FOMC"], "skip CPI": ["on_CPI"], "skip NFP": ["on_NFP"],
            "skip all three": ["on_FOMC", "on_CPI", "on_NFP"]}
    choices = [("sessions", "overnight only (own taps)", own), ("sessions", "every session (own taps)", any_sess),
               ("pre-market", "Asia + London + pre-market", B), ("pre-market", "Asia + London only",
                                                                 B[B.touch_session != "ny_premarket"]),
               ("followers", "with followers", B), ("followers", "no followers", own)]
    choices += [("runner", k, v) for k, v in R.items()]
    choices += [("max risk", f"${c:,}", B[B.risk_usd <= c]) for c in (3500, 2500, 2000, 1500, 1000)]
    choices += [("stacked ES gaps", "trade them", B), ("stacked ES gaps", "skip them", B[~B.stacked_es])]
    choices += [("news days", k, B if v is None else B[~B[v].any(axis=1)]) for k, v in news.items()]
    choices += [("time exit", "none (baseline)", tc["trades_0_no_time_exit"]),
                ("time exit", "4 PM same day", tc["trades_5_400_PM"]), ("time exit", "4 PM next day", tc["trades_6_400_PM_the_next_day"]),
                ("time exit", "12:00 noon", tc["trades_4_1200_noon"])]
    each = pd.DataFrame([{"choice": c, **_periods(n, T)} for c, n, T in choices])
    for p in ("pick", "check"):
        each[f"best_in_{p}"] = each.groupby("choice")[f"{p}_usd_per_month"].transform("max") == each[f"{p}_usd_per_month"]

    grid = []
    for rn, T in R.items():
        for fol in (True, False):
            for cap in (3500, 2500, 2000, 1500, 1000):
                for sk in (False, True):
                    for nn, nv in news.items():
                        if nn == "skip NFP":
                            continue
                        g = T[(T.risk_usd <= cap) & (fol | (T.kind == "own")) & ~(sk & T.stacked_es)]
                        if nv:
                            g = g[~g[nv].any(axis=1)]
                        name = f"{rn} | {'followers' if fol else 'no followers'} | max ${cap:,} | " \
                               f"{'skip stacked ES' if sk else 'all ES gaps'} | {nn}"
                        grid.append(_periods(name, g))
    G = pd.DataFrame(grid)
    ok = G.pick_breaks == 0
    G["pick_rank"] = G.pick_usd_per_month.where(ok).rank(ascending=False, method="min")
    G["check_rank"] = G.check_usd_per_month.rank(ascending=False, method="min")
    G = G.sort_values("pick_rank")
    tabs = {"each_choice": each, "grid_top20_by_pick_period": G.head(20),
            "baseline_in_grid": G[G.plan == "2R + BE | followers | max $3,500 | all ES gaps | trade all news days"]}
    _write(out, "Test (d): out-of-sample check (pick on 2022-2024, check on 2025-2026)", D_DOC, tabs)
    G.to_csv(out / "grid_all_320.csv", index=False)
    return tabs


if __name__ == "__main__":
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    for k, t in {"a": test_a, "b": test_b, "c": test_c, "d": test_d}[sys.argv[1]]().items():
        print(f"\n== {k} ==")
        print(t.to_string(index=False))
