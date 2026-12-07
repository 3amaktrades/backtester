"""Test 3 combinations + Section 4 statistical breakdowns (NQ daily FVG, first tap).

Combinations (built from the Test 3 single-model results, stop swing+10):
  - Candidates: for each model, its best timeframe by avg_R with the session-liquidity target, kept only if
    it has >= 100 trades, profits in at least 4 of 5 years, and positive train AND test expectancy.
  - "A_then_B" (confluence): take model B's trade only if model A also gave its signal on the same setup,
    at or before B's signal candle closed. Fewer trades, should be higher quality if A adds information.
  - "A_or_B" (first of the two): on each setup take whichever of A or B fills first. More trades.
  Exits and costs are exactly those of the single-model trades.

Section 4: statistics only (not filters). Each trade set is split by: direction, gap size (quartiles of all
tapped gaps), gap age (trading days from formation to tap), how deep the entry was inside the gap
(% of the gap), weekday, month, year, session and hour of the entry, tap session, RTH vs overnight tap,
volatility (daily ATR14 as % of price when the gap formed, terciles), trend vs range when the gap formed,
and high-impact news days (CPI, NFP, FOMC on the entry's New York date).
"""
from __future__ import annotations

from itertools import permutations, combinations
from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import NY
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs, first_touch, session_of

T3 = Path("results/nq_daily_fvg/test3_ict_models")
T1 = Path("results/nq_daily_fvg/1.4_1.5_stops_targets")
EVENTS = Path(__file__).parent / "data" / "us_high_impact_events.csv"
STOP, TARGET = "swing_+10", "liq_session"
TEST1_REF = ("10pts", "far_edge_+20", "4R")       # best Test 1 combo on train with 200+ trades, 5/5 years
COLS = ["entry", "stop", "target", "trades", "trades_per_month", "win_rate_pct", "avg_R", "expectancy_usd",
        "profit_factor", "total_usd", "max_account_drawdown_usd", "max_losing_streak", "train_expectancy_usd",
        "test_expectancy_usd", "years_profitable"]


def _grid(trades, setups, months):
    g = st.summarize(trades, setups, months, 0, 0)
    r = trades.assign(R=trades.pnl_pts / trades.stop_dist_pts).groupby(["entry", "stop", "target"]) \
        .R.mean().round(3).rename("avg_R").reset_index()
    return g.merge(r, on=["entry", "stop", "target"])


def combos(trades3, fills3, status3, setups, months):
    single = _grid(trades3, setups, months)
    main = single[(single.stop == STOP) & (single.target == TARGET)].copy()
    main["model"] = main.entry.str.rsplit("_", n=1).str[0]
    good = main[(main.trades >= 100) & (main.years_profitable.str[0].astype(int) >= 4)
                & (main.train_expectancy_usd > 0) & (main.test_expectancy_usd > 0)]
    cand = good.loc[good.groupby("model").avg_R.idxmax()].sort_values("avg_R", ascending=False).entry.tolist()
    sig = status3.dropna(subset=["signal_bar"]).set_index(["model", "fvg_id"]).signal_bar
    fb = fills3.set_index(["level", "fvg_id"])
    tr = trades3[trades3.stop == STOP]
    out = []
    for a, b in permutations(cand, 2):            # A confirms B
        sa = sig.loc[a] if a in sig.index.get_level_values(0) else pd.Series(dtype=float)
        tb = tr[tr.entry == b]
        sb = fb.loc[b].signal_bar.reindex(tb.fvg_id).to_numpy()
        ok = sa.reindex(tb.fvg_id).to_numpy() <= sb
        out.append(tb[ok].assign(entry=f"{a}_then_{b}"))
    for a, b in combinations(cand, 2):            # first of A or B
        x = tr[tr.entry.isin([a, b])].copy()
        x["fb"] = [fb.at[(e, i), "fill_bar"] for e, i in zip(x.entry, x.fvg_id)]
        first = x.sort_values("fb").drop_duplicates(["fvg_id", "stop", "target"])
        out.append(first.drop(columns="fb").assign(entry=f"{a}_or_{b}"))
    ct = pd.concat(out, ignore_index=True)
    g = _grid(ct, setups, months)
    g["kind"] = np.where(g.entry.str.contains("_then_"), "A_then_B (both agree)", "A_or_B (first one)")
    base = single[single.entry.isin(cand) & (single.stop == STOP)].assign(kind="single model")
    return cand, pd.concat([base, g], ignore_index=True), ct


def features(trades, touches, entry_px, adj, daily, events):
    """Add the Section 4 descriptors to every trade (all known at the time of the trade)."""
    t = trades.merge(touches[["fvg_id", "size_pts", "trading_days_to_touch", "touch_time_ny", "formation_date",
                              "top", "bottom"]], on="fvg_id", how="left")
    t = t.merge(entry_px, on=["fvg_id", "entry"], how="left")
    bull = t.direction == "bullish"
    near = np.where(bull, t.top, -t.bottom)
    t["entry_depth_pct"] = (near - t.entry_px_frame) / t.size_pts * 100
    size_bins = np.quantile(touches.loc[touches.touched, "size_pts"], [0, .25, .5, .75, 1])
    size_bins[0], size_bins[-1] = -np.inf, np.inf
    q = size_bins[1:-1]
    t["gap_size"] = pd.cut(t.size_pts, size_bins, labels=[f"Q1 under {q[0]:.0f} pts", f"Q2 {q[0]:.0f}-{q[1]:.0f} pts",
                                                          f"Q3 {q[1]:.0f}-{q[2]:.0f} pts", f"Q4 over {q[2]:.0f} pts"])
    t["gap_age"] = pd.cut(t.trading_days_to_touch, [-1, 1, 3, 10, 30, 1e9],
                          labels=["1 day", "2-3 days", "4-10 days", "11-30 days", "31+ days"])
    t["entry_depth"] = pd.cut(t.entry_depth_pct, [-1e9, 0, 25, 50, 75, 100, 1e9],
                              labels=["above gap (0%)", "0-25%", "25-50%", "50-75%", "75-100%", "past far edge"])
    et = pd.to_datetime(t.entry_time)
    t["weekday"] = et.dt.day_name()
    t["month"] = et.dt.month
    t["year"] = et.dt.year
    t["entry_hour_ny"] = et.dt.hour
    t["entry_session"] = [session_of(h * 60 + m) for h, m in zip(et.dt.hour, et.dt.minute)]
    tap = pd.to_datetime(t.touch_time_ny)
    tap_min = tap.dt.hour * 60 + tap.dt.minute
    t["tap_rth_or_overnight"] = np.where((tap_min >= 570) & (tap_min < 960), "RTH tap (09:30-16:00)", "overnight tap")
    # volatility and trend on the formation day
    atr = st.daily_atr(daily)
    close = daily["close"].to_numpy()
    sma = pd.Series(close).rolling(20).mean().to_numpy()
    day_pos = {d.date(): i for i, d in enumerate(daily.index)}
    k = np.array([day_pos[pd.Timestamp(d).date()] for d in t.formation_date])
    atr_pct = atr[k] / close[k] * 100
    all_k = np.array([day_pos[pd.Timestamp(d).date()] for d in touches.loc[touches.touched, "formation_date"]])
    vb = np.nanquantile(atr[all_k] / close[all_k] * 100, [1 / 3, 2 / 3])
    t["volatility"] = np.select([atr_pct < vb[0], atr_pct < vb[1]],
                                [f"low (ATR < {vb[0]:.2f}% of price)", "medium"], f"high (ATR > {vb[1]:.2f}%)")
    slope = (sma[k] - sma[np.maximum(k - 5, 0)]) / atr[k]
    sgn = np.where(bull, 1, -1)
    t["trend"] = np.select([np.abs(slope) <= 0.5, np.sign(slope) == sgn], ["ranging", "trending, same way as gap"],
                           "trending, against the gap")
    ev = events.groupby("date").event.apply(lambda x: "+".join(sorted(set(x))))
    d = et.dt.strftime("%Y-%m-%d")
    t["news_day"] = d.map(ev).fillna("no major news")
    t["news_any"] = np.where(t.news_day == "no major news", "no major news", "CPI / NFP / FOMC day")
    return t


CATS = ["direction", "gap_size", "gap_age", "entry_depth", "weekday", "month", "year", "entry_session",
        "entry_hour_ny", "touch_session", "tap_rth_or_overnight", "volatility", "trend", "news_any", "news_day"]


def breakdown(t):
    t = t.assign(R=t.pnl_pts / t.stop_dist_pts, win=t.pnl_usd > 0)
    rows = []
    for c in CATS:
        for v, g in t.groupby(c, observed=True, sort=True):
            gw, gl = g.pnl_usd[g.pnl_usd > 0].sum(), -g.pnl_usd[g.pnl_usd <= 0].sum()
            rows.append({"category": c, "bucket": v, "trades": len(g), "share_pct": round(100 * len(g) / len(t), 1),
                         "win_rate_pct": round(100 * g.win.mean(), 1), "avg_usd": round(g.pnl_usd.mean(), 0),
                         "avg_R": round(g.R.mean(), 3), "total_usd": round(g.pnl_usd.sum(), 0),
                         "profit_factor": round(gw / gl, 2) if gl > 0 else np.inf})
    return pd.DataFrame(rows)


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_combo=T3 / "combinations",
        out_s4="results/nq_daily_fvg/section4_breakdowns") -> dict:
    out_combo, out_s4 = Path(out_combo), Path(out_s4)
    out_combo.mkdir(parents=True, exist_ok=True)
    out_s4.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    fvgs = detect_daily_fvgs(daily)
    touches = first_touch(raw, adj, offset, daily, fvgs)
    touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
    setups = int(touches.touched.sum())
    months = (adj.index[-1] - adj.index[0]).days / 30.44
    events = pd.read_csv(EVENTS, comment="#")

    trades3 = pd.read_parquet(T3 / "all_trades.parquet")
    fills3 = pd.read_csv(T3 / "entries.csv")
    status3 = pd.read_csv(T3 / "signal_status_per_setup.csv")
    cand, cgrid, ctrades = combos(trades3, fills3, status3, setups, months)
    cgrid.to_csv(out_combo / "all_combinations.csv", index=False)
    ctrades.to_parquet(out_combo / "combo_trades.parquet", index=False)
    ok = cgrid[(cgrid.target == TARGET)]
    tabs = {
        "candidates_single_models": cgrid[(cgrid.kind == "single model") & (cgrid.target == TARGET)]
            .sort_values("avg_R", ascending=False)[["kind"] + COLS],
        "best_confluence_A_then_B": ok[(ok.kind.str.startswith("A_then")) & (ok.trades >= 60)]
            .sort_values("avg_R", ascending=False).head(20)[["kind"] + COLS],
        "best_first_of_A_or_B": ok[ok.kind.str.startswith("A_or")].sort_values("avg_R", ascending=False)
            .head(15)[["kind"] + COLS],
        "robust_combos_every_year_profitable": cgrid[(cgrid.kind != "single model") & cgrid.all_years_profitable
            & (cgrid.trades >= 60) & (cgrid.train_expectancy_usd > 0) & (cgrid.test_expectancy_usd > 0)]
            .sort_values("avg_R", ascending=False).head(25)[["kind"] + COLS],
    }
    with open(out_combo / "summary.md", "w", encoding="utf-8") as f:
        f.write("# Test 3 combinations of the best ICT models\n\n```\n" + __doc__.split("Section 4:")[0] + "```\n\n")
        f.write(f"Candidates: {', '.join(cand)}. Stop swing+10 for all.\n\n")
        for n, t in tabs.items():
            t.to_csv(out_combo / f"{n}.csv", index=False)
            f.write(f"## {n}\n\n{_md(t)}\n\n")

    # ---- Section 4 ----
    sets = {}
    t1 = pd.read_parquet(T1 / "all_trades.parquet")
    t1 = t1[(t1.entry == TEST1_REF[0]) & (t1.stop == TEST1_REF[1]) & (t1.target == TEST1_REF[2])]
    f1, _ = st.find_fills(adj, daily, touches)
    px1 = f1[["fvg_id", "level", "entry"]].rename(columns={"level": "entry", "entry": "entry_px_frame"})
    sets[f"Test1 {' / '.join(TEST1_REF)}"] = (t1, px1)
    px3 = fills3[["fvg_id", "level", "entry"]].rename(columns={"level": "entry", "entry": "entry_px_frame"})
    sets["Test2 benchmark IFVG_5m swing+10 session target"] = (
        trades3[(trades3.entry == "IFVG_5m") & (trades3.stop == STOP) & (trades3.target == TARGET)], px3)
    singles = tabs["candidates_single_models"]
    for e in [x for x in singles.entry if x != "IFVG_5m"][:3]:
        sets[f"Test3 {e} swing+10 session target"] = (
            trades3[(trades3.entry == e) & (trades3.stop == STOP) & (trades3.target == TARGET)], px3)
    rc = tabs["robust_combos_every_year_profitable"]
    rc = rc[rc.target == TARGET]
    if len(rc):
        e = rc.entry.iloc[0]
        ct = ctrades[(ctrades.entry == e) & (ctrades.target == TARGET)]
        sets[f"Test3 combo {e}"] = (ct, None)
    allf, allb = [], []
    for name, (tr, px) in sets.items():
        if px is None:     # combo: look up the entry price of whichever model's trade it is
            src = trades3.merge(px3, on=["fvg_id", "entry"])
            key = tr.merge(src[["fvg_id", "stop", "target", "pnl_pts", "entry_time", "entry_px_frame"]],
                           on=["fvg_id", "stop", "target", "pnl_pts", "entry_time"], how="left") \
                .drop_duplicates(["fvg_id", "stop", "target"])
            px = key[["fvg_id", "entry", "entry_px_frame"]]
        ft = features(tr, touches, px, adj, daily, events).assign(trade_set=name)
        allf.append(ft)
        allb.append(breakdown(ft).assign(trade_set=name))
    feats = pd.concat(allf, ignore_index=True)
    bd = pd.concat(allb, ignore_index=True)
    feats.to_csv(out_s4 / "trades_with_features.csv", index=False)
    bd.to_csv(out_s4 / "all_breakdowns.csv", index=False)
    with open(out_s4 / "summary.md", "w", encoding="utf-8") as f:
        f.write("# Section 4: statistical breakdowns (not filters)\n\n```\n" + "Section 4:" +
                __doc__.split("Section 4:")[1] + "```\n\n")
        f.write("Trade sets: " + "; ".join(sets) + ".\n\nSmall buckets (under ~20 trades) are noise.\n\n")
        for c in CATS:
            piv = bd[bd.category == c].pivot_table(index="bucket", columns="trade_set",
                                                   values=["trades", "avg_R"], observed=True, sort=False)
            piv.columns = [f"{b} | {a}" for a, b in piv.columns]
            piv = piv[sorted(piv.columns)].reset_index()
            piv.to_csv(out_s4 / f"by_{c}.csv", index=False)
            f.write(f"## by {c} (trades and avg_R per trade set)\n\n{_md(piv)}\n\n")
    return {"combo_tables": tabs, "breakdowns": bd, "sets": list(sets), "candidates": cand}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 400)
    for k, v in res["combo_tables"].items():
        print(f"\n== {k} ==")
        print(v.to_string(index=False))
    print(res["sets"])
    print(res["breakdowns"].to_string(index=False))
