"""Test 2.3 + 2.4: confirmation timing windows and liquidity-based targets.

Setups and entries as in Test 2 (1m / 3m / 5m inversions after the first tap of a clean daily
FVG; models A, B, C and D = 1m+5m). New here:

2.3 Confirmation window: the inverting candle must close within 5 / 15 / 30 / 60 / 120 minutes
    of the tap, or before the end of the session the tap happened in. "24h" is the earlier
    Test 2 rule, kept as the baseline. If the window expires or the daily gap is invalidated
    (daily close beyond its far edge) first, the setup is cancelled. Retest limit orders (B, C)
    placed after a confirmation inside the window may still fill later (up to 24h after the tap).

2.4 Stop: beyond the swing (lowest low / highest high from the tap to the inversion candle)
    + 5 or + 10 pts. Targets: 1R..5R, and liquidity levels (long setups shown; shorts mirror):
      liq_pdh        previous trading day's high, if not already taken out before entry
      liq_session    nearest untaken high of the last completed Asia (18-00), London (00-07)
                     or New York (09:30-16:00) session
      liq_daily_fvg  near edge of the nearest untouched opposing daily FVG above
      liq_daily_swing nearest untaken daily swing high (3-candle fractal, confirmed)
      liq_nearest    the closest of all of the above
    A liquidity target must be at least 10 pts beyond the entry; if none exists, that trade is
    not taken for that target (counted).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import NY, trading_day
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs, first_touch
from backtester.studies.daily_fvg_ifvg import build_entries
from backtester.studies.daily_fvg_reaction import _session_block_end

TFS = [1, 3, 5]
MULTI = [(1, 5)]
WINDOWS = [5, 15, 30, 60, 120, "eos", None]
STOPS = [("swing_+5", "swing", 5), ("swing_+10", "swing", 10)]
LIQ = ["liq_pdh", "liq_session", "liq_daily_fvg", "liq_daily_swing", "liq_nearest"]
TARGETS = [(f"{r:g}R", "r", r) for r in (1, 1.5, 2, 3, 4, 5)] + [(c, "col", c) for c in LIQ]
LOOKBACK_DAYS = 120
LIQ_SESSIONS = [("asia", 18 * 60, 24 * 60), ("london", 0, 7 * 60), ("ny", 9 * 60 + 30, 16 * 60)]


def wname(w):
    return "24h" if w is None else ("end_of_session" if w == "eos" else f"{w}min")


def _liq_blocks(adj):
    ny = adj.index.tz_convert(NY)
    mod = np.asarray(ny.hour * 60 + ny.minute)
    tday = np.asarray(trading_day(adj.index))
    lab = np.full(len(adj), -1)
    for j, (_, s0, e0) in enumerate(LIQ_SESSIONS):
        lab[(mod >= s0) & (mod < e0)] = j
    chg = np.r_[True, (lab[1:] != lab[:-1]) | (tday[1:] != tday[:-1])]
    starts = np.flatnonzero(chg)
    ends = np.r_[starts[1:] - 1, len(lab) - 1]
    keep = lab[starts] >= 0
    return starts[keep], ends[keep], lab[starts][keep]


def add_liquidity(fills, adj, daily, fvgs) -> pd.DataFrame:
    h, l = adj["high"].to_numpy(), adj["low"].to_numpy()
    dfi, dli = daily["first_i"].to_numpy(), daily["last_i"].to_numpy()
    dh, dl = daily["high"].to_numpy(), daily["low"].to_numpy()
    bs, be, blab = _liq_blocks(adj)
    bhi = np.maximum.reduceat(h, bs)
    blo = np.minimum.reduceat(l, bs)
    # block max/min must not run into the next block start; reduceat covers [start_i, start_{i+1}) which
    # includes non-session bars between blocks, so recompute exactly where they differ
    for i in range(len(bs)):
        bhi[i] = h[bs[i]:be[i] + 1].max()
        blo[i] = l[bs[i]:be[i] + 1].min()
    n_days = len(daily)
    frac_hi = np.r_[False, (dh[1:-1] > dh[:-2]) & (dh[1:-1] > dh[2:]), False]
    frac_lo = np.r_[False, (dl[1:-1] < dl[:-2]) & (dl[1:-1] < dl[2:]), False]
    fv_k = fvgs["k_idx"].to_numpy()
    fv_dir = fvgs["direction"].to_numpy()
    fv_top, fv_bot = fvgs["top"].to_numpy(), fvgs["bottom"].to_numpy()

    out = {c: [] for c in LIQ}
    for fr in fills.itertuples(index=False):
        f, E, bull = fr.fill_bar, fr.entry, fr.sgn == 1
        H = h if bull else -l
        DH = dh if bull else -dl
        td = int(np.searchsorted(dfi, f, side="right") - 1)
        lo_d = max(td - LOOKBACK_DAYS, 1)
        m0 = H[dfi[td]:f].max() if f > dfi[td] else -np.inf      # today, before the entry bar
        # sufmax[d] = highest (frame) high from the start of day d up to the bar before entry
        seg = DH[lo_d:td]
        suf = np.maximum.accumulate(seg[::-1])[::-1] if len(seg) else seg
        def since_day(d):
            if d >= td:
                return m0
            return max(suf[d - lo_d], m0)
        lvls = {}
        # previous day high
        pdh = DH[td - 1]
        lvls["liq_pdh"] = pdh if m0 < pdh else np.nan
        # sessions: last completed block of each kind before the entry bar
        j = int(np.searchsorted(be, f, side="left")) - 1
        cand, seen = [], set()
        while j >= 0 and len(seen) < 3 and f - be[j] < 3000:
            if blab[j] not in seen:
                seen.add(blab[j])
                lv = bhi[j] if bull else -blo[j]
                taken = H[be[j] + 1:f].max() if f > be[j] + 1 else -np.inf
                if taken < lv:
                    cand.append(lv)
            j -= 1
        cand = [c for c in cand if c >= E + st.MIN_LIQ_DIST]
        lvls["liq_session"] = min(cand) if cand else np.nan
        # opposing daily FVG near edge (bull setup -> bearish FVG bottom above)
        want = "bearish" if bull else "bullish"
        cand = []
        for k, d_, t_, b_ in zip(fv_k, fv_dir, fv_top, fv_bot):
            if d_ != want or k >= td or k < lo_d:
                continue
            lv = b_ if bull else -t_
            if lv >= E + st.MIN_LIQ_DIST and since_day(k + 1) < lv:
                cand.append(lv)
        lvls["liq_daily_fvg"] = min(cand) if cand else np.nan
        # daily swing high (fractal at k, confirmed at close of k+1)
        frac = frac_hi if bull else frac_lo
        cand = []
        for k in range(lo_d, td - 1):
            if frac[k]:
                lv = DH[k]
                if lv >= E + st.MIN_LIQ_DIST and since_day(k + 2) < lv:
                    cand.append(lv)
        lvls["liq_daily_swing"] = min(cand) if cand else np.nan
        vals = [v for v in lvls.values() if np.isfinite(v) and v >= E + st.MIN_LIQ_DIST]
        lvls["liq_nearest"] = min(vals) if vals else np.nan
        for c in LIQ:
            out[c].append(lvls[c])
    return fills.assign(**out)


def _r_metrics(g):
    R = g.pnl_pts / g.stop_dist_pts
    return {"avg_R": round(R.mean(), 3), "median_stop_pts": round(g.stop_dist_pts.median(), 1)}


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir="results/nq_daily_fvg/test2.3_2.4_timing_liquidity") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    fvgs = detect_daily_fvgs(daily)
    touches = first_touch(raw, adj, offset, daily, fvgs)
    touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
    setups = int(touches.touched.sum())
    block_end = _session_block_end(adj)
    months = (adj.index[-1] - adj.index[0]).days / 30.44

    all_tr, grids, counts = [], [], []
    for w in WINDOWS:
        fills, status = build_entries(adj, daily, touches, tfs=TFS, multi=MULTI, conf_min=w, block_end=block_end)
        fills = add_liquidity(fills, adj, daily, fvgs)
        tr = st.simulate(adj, raw, fills, stops=STOPS, targets=TARGETS).assign(window=wname(w))
        all_tr.append(tr)
        g = st.summarize(tr, setups, months, 0, 0).assign(window=wname(w))
        rm = tr.groupby(["entry", "stop", "target"]).apply(_r_metrics, include_groups=False).apply(pd.Series).reset_index()
        grids.append(g.merge(rm, on=["entry", "stop", "target"]))
        c = status.groupby("model").traded.sum().rename("setups_traded").reset_index().assign(window=wname(w))
        counts.append(c)
        fills.assign(window=wname(w)).to_csv(out_dir / f"entries_{wname(w)}.csv", index=False)
    trades = pd.concat(all_tr, ignore_index=True)
    trades.to_parquet(out_dir / "all_trades.parquet", index=False)
    grid = pd.concat(grids, ignore_index=True)
    grid.to_csv(out_dir / "all_combinations.csv", index=False)

    worder = [wname(w) for w in WINDOWS]
    cnt = pd.concat(counts).pivot(index="model", columns="window", values="setups_traded")[worder].reset_index()
    cnt.insert(1, "setups", setups)

    cols = ["window", "entry", "stop", "target", "trades", "trades_per_month", "win_rate_pct", "avg_R",
            "median_stop_pts", "expectancy_usd", "profit_factor", "total_usd", "max_account_drawdown_usd",
            "max_losing_streak", "train_expectancy_usd", "test_expectancy_usd", "years_profitable"]
    key = grid[grid.entry.isin(["A_1m", "B_1m", "B_3m", "B_5m", "C_5m", "D_B_1m+5m"]) & (grid.stop == "swing_+10")
               & grid.target.isin(["2R", "3R", "liq_nearest"])].copy()
    key["wo"] = key.window.map({w: i for i, w in enumerate(worder)})
    window_effect = key.sort_values(["entry", "target", "wo"])[cols]

    # window effect averaged over all models / stops / targets (shows the general direction)
    avg = grid[grid.trades >= 30].groupby("window").agg(combos=("trades", "size"), avg_trades=("trades", "mean"),
                                                        avg_win_rate=("win_rate_pct", "mean"),
                                                        avg_R=("avg_R", "mean"), avg_expectancy=("expectancy_usd", "mean"),
                                                        share_profitable=("expectancy_usd", lambda x: (x > 0).mean())) \
        .reindex(worder).round(3).reset_index()

    base = grid[grid.window == "24h"]
    liq_vs_r = base[base.stop == "swing_+10"].copy()
    liq_vs_r["o"] = liq_vs_r.target.map({t[0]: i for i, t in enumerate(TARGETS)})
    liq_vs_r = liq_vs_r.sort_values(["entry", "o"])[cols]

    ok = grid[(grid.train_trades >= 40) & (grid.test_trades >= 15)]
    robust = ok[ok.all_years_profitable & (ok.test_expectancy_usd > 0)].sort_values("avg_R", ascending=False).head(30)[cols]
    picks = ok.sort_values("train_expectancy_usd", ascending=False).head(30)[cols]

    # Test 1 reference (direct limit at the gap, far-edge stop) in R terms
    t1p = Path(out_dir).parent / "1.4_1.5_stops_targets" / "all_trades.parquet"
    ref = pd.DataFrame()
    if t1p.exists():
        t1 = pd.read_parquet(t1p)
        t1 = t1[t1.entry.isin(["touch", "5pts", "10pts", "30pts"]) & t1.stop.isin(["far_edge_+5", "far_edge_+20"])
                & t1.target.isin(["1R", "2R", "3R", "5R"])]
        t1 = t1.assign(R=t1.pnl_pts / t1.stop_dist_pts)
        ref = t1.groupby(["entry", "stop", "target"]).agg(trades=("R", "size"), win_rate_pct=("pnl_usd", lambda x: round(100 * (x > 0).mean(), 1)),
                                                          avg_R=("R", "mean"), median_stop_pts=("stop_dist_pts", "median"),
                                                          expectancy_usd=("pnl_usd", "mean")).round(3).reset_index()

    tables = {"setups_traded_by_window": cnt, "window_effect_overall": avg, "window_effect_key_models": window_effect,
              "liquidity_vs_R_targets_24h": liq_vs_r, "robust_every_year_profitable_by_avg_R": robust,
              "top30_chosen_on_train_then_tested": picks, "test1_direct_entry_reference_in_R": ref}
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("# NQ daily FVG, Test 2.3 + 2.4: confirmation timing and liquidity targets\n\n")
        f.write(f"{setups} setups, {len(grid):,} combinations, {len(trades):,} simulated trades.\n\n")
        f.write("## How it works (simple)\n\n" + (__doc__ or "") + "\n\nCosts as before ($2.50/side commission "
                "PLACEHOLDER, 1 tick stop slippage, limits 1 tick through, stop first if both hit in one minute). "
                "avg_R = average result per trade in units of what you risked. Train = before 2025, Test = 2025-26.\n\n")
        for name, t in tables.items():
            t.to_csv(out_dir / f"{name}.csv", index=False)
            f.write(f"## {name}\n\n{_md(t)}\n\n")
    return {"grid": grid, "tables": tables}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    for k, v in res["tables"].items():
        print(f"\n== {k} ==")
        print(v.head(60).to_string(index=False))
