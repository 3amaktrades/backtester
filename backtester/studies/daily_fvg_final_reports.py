"""Sections 5-7: full performance metrics, integrity audit and the three final reports (NQ daily FVG).

Reads the per-trade files written by Tests 1-3 and computes, for EVERY strategy/parameter combination:
profitability, trading frequency, risk/consistency, confidence intervals, in-sample / validation /
out-of-sample results. Then: walk-forward selection, multiple-testing corrections (Deflated Sharpe Ratio and
White's Reality Check), an overlapping-position check, a look-ahead (truncation) audit of the signal code,
and the final ranking.

Definitions (simple)
  Win / loss / break-even: result after costs above +$10 / below -$10 / within +-$10 (half a point).
  R = result in points / stop size in points (1R = what the trade risked).
  Avg realized RR = average winning trade in R / average losing trade in R (size, not sign).
  Drawdown per trade = worst move against the entry while the trade was open (points).
  Run per trade = best move in favour while the trade was open (points).
  Max drawdown = biggest drop of the running account P&L (1 contract, trades in exit order).
  95% CI = range that holds the true average 95% of the time if the future looks like the past.
  Periods: in-sample = Dec 2021 to Dec 2023, validation = 2024, out-of-sample = 2025 to Dec 2026.
"""
from __future__ import annotations

from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import trading_day
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs, first_touch

ROOT = Path("results/nq_daily_fvg")
OUT = ROOT / "final_reports"
BE_USD = 10.0
VAL_START, OOS_START = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-01-01")
MIN_TRADES = 30          # below this a result is rejected outright
SMALL = 100              # below this a result is flagged as a small sample
N = NormalDist()

FAMILIES = {
    # name: (report, trades file, extra key column, status file)
    "T1_direct_limit": (1, "1.4_1.5_stops_targets/all_trades.parquet", None, None),
    "T2_ifvg": (2, "test2_ifvg/all_trades.parquet", None, "test2_ifvg/entry_status_per_setup.csv"),
    "T2b_ifvg_inversion_stop": (2, "test2b_ifvg_stop_at_inversion/all_trades.parquet", None,
                                "test2b_ifvg_stop_at_inversion/entry_status_per_setup.csv"),
    "T2.3_window_liquidity": (2, "test2.3_2.4_timing_liquidity/all_trades.parquet", "window", None),
    "T3_ict_single": (3, "test3_ict_models/all_trades.parquet", None, "test3_ict_models/signal_status_per_setup.csv"),
    "T3_ict_combo": (3, "test3_ict_models/combinations/combo_trades.parquet", None, None),
}


def _streaks(sign):
    best_w = best_l = w = l = 0
    for s in sign:
        w = w + 1 if s > 0 else 0
        l = l + 1 if s < 0 else 0
        best_w, best_l = max(best_w, w), max(best_l, l)
    return best_w, best_l


def metrics(g: pd.DataFrame, span_days: float, n_trading_days: int, setups: int, signals: float) -> dict:
    g = g.sort_values("exit_time", kind="stable")
    p = g.pnl_usd.to_numpy()
    R = (g.pnl_pts / g.stop_dist_pts).to_numpy()
    n = len(p)
    win, loss = p > BE_USD, p < -BE_USD
    be = ~win & ~loss
    sign = np.where(win, 1, np.where(loss, -1, 0))
    eq = np.cumsum(p)
    dd = float((np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max())
    eqR = np.cumsum(R)
    ddR = float((np.maximum.accumulate(np.r_[0, eqR]) - np.r_[0, eqR]).max())
    mw, ml = _streaks(sign)
    gw, gl = p[p > 0].sum(), -p[p < 0].sum()
    sd, sdR = p.std(ddof=1) if n > 1 else np.nan, R.std(ddof=1) if n > 1 else np.nan
    z = 1.96
    wr = win.mean()
    den = 1 + z * z / n
    wl = (wr + z * z / (2 * n) - z * np.sqrt(wr * (1 - wr) / n + z * z / (4 * n * n))) / den
    wh = (wr + z * z / (2 * n) + z * np.sqrt(wr * (1 - wr) / n + z * z / (4 * n * n))) / den
    et = pd.to_datetime(g.entry_time)
    gaps = np.diff(np.sort(et.to_numpy())).astype("timedelta64[m]").astype(float) / 1440 if n > 1 else np.array([np.nan])
    mon = g.groupby(et.dt.to_period("M")).pnl_usd.sum()
    yr = g.groupby(et.dt.year).pnl_usd.sum()
    yr = yr[yr.index >= 2022]
    dur_h = (pd.to_datetime(g.exit_time) - et).dt.total_seconds() / 3600
    out = {
        "trades": n, "sample_flag": "REJECT (<30)" if n < MIN_TRADES else ("small (<100)" if n < SMALL else "ok"),
        "win_rate_pct": round(100 * wr, 1), "win_rate_95ci": f"{100 * wl:.0f}-{100 * wh:.0f}",
        "loss_rate_pct": round(100 * loss.mean(), 1), "breakeven_rate_pct": round(100 * be.mean(), 1),
        "avg_realized_rr": round(R[win].mean() / -R[loss].mean(), 2) if loss.any() and win.any() else np.nan,
        "avg_win_usd": round(p[win].mean(), 0) if win.any() else 0.0,
        "avg_loss_usd": round(p[loss].mean(), 0) if loss.any() else 0.0,
        "expectancy_pts": round(g.pnl_pts.mean(), 2), "expectancy_usd": round(p.mean(), 1),
        "expectancy_usd_95ci": f"{p.mean() - z * sd / np.sqrt(n):.0f} to {p.mean() + z * sd / np.sqrt(n):.0f}" if n > 1 else "",
        "avg_R": round(R.mean(), 3), "avg_R_ci_low": round(R.mean() - z * sdR / np.sqrt(n), 3) if n > 1 else np.nan,
        "avg_R_ci_high": round(R.mean() + z * sdR / np.sqrt(n), 3) if n > 1 else np.nan,
        "profit_factor": round(gw / gl, 2) if gl > 0 else np.inf, "net_profit_usd": round(p.sum(), 0),
        "eligible_setups": setups, "setups_with_signal": signals,
        "fill_rate_pct": round(100 * n / signals, 1) if signals else np.nan,
        "missed_by_confirmation_pct": round(100 * (1 - signals / setups), 1) if setups else np.nan,
        "trades_per_day": round(n / n_trading_days, 3), "trades_per_week": round(n / (span_days / 7), 2),
        "trades_per_month": round(n / (span_days / 30.44), 2), "trades_per_year": round(n / (span_days / 365.25), 1),
        "avg_days_between_trades": round(np.nanmean(gaps), 1),
        "monthly_expectancy_usd": round(p.sum() / (span_days / 30.44), 0),
        "monthly_expectancy_R": round(R.sum() / (span_days / 30.44), 2),
        "max_drawdown_usd": round(dd, 0), "max_drawdown_R": round(ddR, 1),
        "max_consecutive_losses": ml, "max_consecutive_wins": mw,
        "avg_trade_drawdown_pts": round(g.drawdown_pts.mean(), 1), "avg_trade_run_pts": round(g.run_pts.mean(), 1),
        "avg_duration_hours": round(dur_h.mean(), 1), "median_duration_hours": round(dur_h.median(), 1),
        "profitable_months_pct": round(100 * (mon > 0).mean(), 1), "months_traded": len(mon),
        "profitable_years_pct": round(100 * (yr > 0).mean(), 0), "years_profitable": f"{int((yr > 0).sum())}/{len(yr)}",
        "same_minute_flagged_pct": round(100 * g.same_minute_stop_and_target.mean(), 1),
        "sharpe_per_trade_R": round(R.mean() / sdR, 4) if n > 1 and sdR > 0 else np.nan,
        "skew_R": round(pd.Series(R).skew(), 3), "kurt_R": round(pd.Series(R).kurt() + 3, 3),
    }
    for name, m in (("insample", et < VAL_START), ("validation", (et >= VAL_START) & (et < OOS_START)),
                    ("oos", et >= OOS_START)):
        m = m.to_numpy()
        out[f"{name}_trades"] = int(m.sum())
        out[f"{name}_avg_R"] = round(R[m].mean(), 3) if m.any() else np.nan
        out[f"{name}_expectancy_usd"] = round(p[m].mean(), 1) if m.any() else np.nan
    for y, v in yr.items():
        out[f"y{y}_usd"] = round(v, 0)
    return out


def load_family(name, setups):
    rep, f, extra, status = FAMILIES[name]
    t = pd.read_parquet(ROOT / f)
    if extra:
        t["entry"] = t["entry"] + "@" + t[extra]
    t["strategy"] = t.entry + " | " + t.stop + " | " + t.target
    # setups where the entry model produced a signal (confirmation passed)
    if status:
        s = pd.read_csv(ROOT / status)
        col = "model"
        no_sig = {"no_signal", "no_inversion"}
        sig = s[~s.reason.isin(no_sig)].groupby(col).fvg_id.nunique()
        signals = t.entry.map(sig).fillna(t.groupby("entry").fvg_id.transform("nunique"))
    else:
        signals = t.groupby("entry").fvg_id.transform("nunique") if rep > 1 else pd.Series(setups, index=t.index)
    t["signals"] = signals.to_numpy()
    t["family"], t["report"] = name, rep
    return t


def deflated_sharpe(sr, n, skew, kurt, sr_var, trials):
    """Probability the true Sharpe is above what the best of `trials` random strategies would show."""
    if trials < 2 or not np.isfinite(sr) or n < 3:
        return np.nan
    g = 0.5772156649
    e = np.e
    sr0 = np.sqrt(sr_var) * ((1 - g) * N.inv_cdf(1 - 1 / trials) + g * N.inv_cdf(1 - 1 / (trials * e)))
    den = np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr * sr, 1e-9))
    return N.cdf((sr - sr0) * np.sqrt(n - 1) / den)


def reality_check(mat: np.ndarray, reps=2000, block=3, seed=7):
    """White's Reality Check (stationary bootstrap) on a months x strategies matrix of monthly R.

    Null: the best strategy has no real edge (true mean <= 0). Returns the p-value."""
    rng = np.random.default_rng(seed)
    T = mat.shape[0]
    mu = mat.mean(0)
    v = np.sqrt(T) * mu.max()
    cnt = 0
    for _ in range(reps):
        idx = np.empty(T, int)
        i = rng.integers(T)
        for t in range(T):
            idx[t] = i
            i = rng.integers(T) if rng.random() < 1 / block else (i + 1) % T
        vb = np.sqrt(T) * (mat[idx].mean(0) - mu).max()
        cnt += vb >= v
    return (cnt + 1) / (reps + 1)


def walk_forward(t: pd.DataFrame, years=(2023, 2024, 2025, 2026), min_prior=40):
    """Anchored walk-forward: each year, pick the combo with the best avg R on ALL earlier data
    (>= min_prior earlier trades), then trade only that combo in the next year."""
    t = t.assign(R=t.pnl_pts / t.stop_dist_pts, yr=pd.to_datetime(t.entry_time).dt.year)
    picks, oos = [], []
    for y in years:
        prior = t[t.yr < y].groupby("strategy").R.agg(["mean", "size"])
        prior = prior[prior["size"] >= min_prior]
        if prior.empty:
            continue
        best = prior["mean"].idxmax()
        cur = t[(t.yr == y) & (t.strategy == best)]
        picks.append({"year": y, "picked": best, "prior_avg_R": round(prior.loc[best, "mean"], 3),
                      "prior_trades": int(prior.loc[best, "size"]), "year_trades": len(cur),
                      "year_avg_R": round(cur.R.mean(), 3) if len(cur) else np.nan,
                      "year_usd": round(cur.pnl_usd.sum(), 0)})
        oos.append(cur)
    o = pd.concat(oos) if oos else t.iloc[:0]
    return pd.DataFrame(picks), o


def one_position(g: pd.DataFrame):
    """Keep a trade only if no earlier kept trade is still open (no stacking of positions)."""
    g = g.sort_values("entry_time")
    keep, last_exit = [], pd.Timestamp.min
    for et, xt in zip(g.entry_time, g.exit_time):
        ok = et >= last_exit
        keep.append(ok)
        if ok:
            last_exit = xt
    return g[np.array(keep)]


def max_concurrent(g):
    ev = np.r_[pd.to_datetime(g.entry_time).to_numpy(), pd.to_datetime(g.exit_time).to_numpy()]
    d = np.r_[np.ones(len(g)), -np.ones(len(g))]
    o = np.lexsort((d, ev))
    return int(np.cumsum(d[o]).max()) if len(g) else 0


def lookahead_audit(adj, daily, touches, es_adj):
    """Truncation test: re-detect every Test 2 inversion and Test 3 signal using ONLY bars up to the
    signal candle (the future is cut off). Any difference = look-ahead. Returns a table of counts."""
    from backtester.studies import daily_fvg_ict_models as im
    from backtester.studies.daily_fvg_ifvg import find_inversion, ltf_bars
    rows = []
    t_ns = adj.index.asi8
    n = len(adj)
    day_first_i, day_last_i = daily["first_i"].to_numpy(), daily["last_i"].to_numpy()
    dopen = daily["open"].to_numpy()
    ny = adj.index.tz_convert("America/New_York")
    mod1 = np.asarray(ny.hour * 60 + ny.minute)
    for m in im.TFS:
        B = ltf_bars(adj, m)
        eb = ltf_bars(es_adj, m)
        ek = es_adj.index.asi8[eb["first"]] // (m * 60_000_000_000)
        checked = bad = checked_inv = bad_inv = 0
        for r in touches[touches.touched].itertuples(index=False):
            t0 = int(adj.index.searchsorted(pd.Timestamp(r.touch_time_utc)))
            sgn = 1 if r.direction == "bullish" else -1
            far = r.bottom if sgn == 1 else -r.top
            td_k = int(np.searchsorted(day_first_i, t0, side="right") - 1)
            inv = daily["close"].to_numpy()[td_k:] * sgn < far
            inv_bar = day_last_i[td_k + int(np.argmax(inv))] if inv.any() else n - 1
            wend = min(int(np.searchsorted(t_ns, t_ns[t0] + im.WAIT_MIN * 60_000_000_000)) - 1, inv_bar, n - 1)
            lb = int(np.searchsorted(t_ns, t_ns[t0] - im.LOOKBACK_MIN * 60_000_000_000))
            res = find_inversion(B, sgn, t0, wend, lb)
            if res is not None:
                checked_inv += 1
                res2 = find_inversion(B, sgn, t0, res[0], lb)     # future after the inversion close removed
                bad_inv += res2 is None or tuple(res2) != tuple(res)
            first, last = B["first"], B["last"]
            a = int(np.searchsorted(last, lb, side="left"))
            b = int(np.searchsorted(first, wend, side="right"))
            if b - a < 5:
                continue
            if sgn == 1:
                O, H, L, C = B["o"][a:b], B["h"][a:b], B["l"][a:b], B["c"][a:b]
            else:
                O, H, L, C = -B["o"][a:b], -B["l"][a:b], -B["h"][a:b], -B["c"][a:b]
            lst, fst = last[a:b], first[a:b]
            p0 = int(np.searchsorted(lst, t0, side="left"))
            pend = int(np.searchsorted(lst, wend, side="right")) - 1
            if p0 >= pend:
                continue
            mod = mod1[fst]
            kq = t_ns[fst] // (m * 60_000_000_000)
            pos = np.clip(np.searchsorted(ek, kq), 0, len(ek) - 1)
            es_l = np.where(ek[pos] == kq, eb["l"][pos] if sgn == 1 else -eb["h"][pos], np.nan)
            sig = im.signals_for_slice(O, H, L, C, p0, pend, mod, es=es_l, day_open=dopen[td_k] * sgn)
            for name, (sb, kind, price, extra) in sig.items():
                cut = extra.get("deadline", sb)          # OTE: the limit level is set before its fill candle
                if cut < p0 + 1 or cut > pend:
                    continue
                s2 = im.signals_for_slice(O[:cut + 1], H[:cut + 1], L[:cut + 1], C[:cut + 1], p0, cut, mod[:cut + 1],
                                          es=es_l[:cut + 1], day_open=dopen[td_k] * sgn)
                checked += 1
                v = s2.get(name)
                same = v is not None and v[0] == sb and v[1] == kind and (price is None or np.isclose(v[2], price))
                bad += not same
        rows.append({"timeframe": f"{m}m", "test3_signals_checked": checked, "test3_signals_changed": bad,
                     "inversions_checked": checked_inv, "inversions_changed": bad_inv})
    return pd.DataFrame(rows)


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", es_dir="data/raw/ES.v.0_ohlcv-1m", audit=True) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    fvgs = detect_daily_fvgs(daily)
    touches = first_touch(raw, adj, offset, daily, fvgs)
    touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
    setups = int(touches.touched.sum())
    span_days = (adj.index[-1] - adj.index[0]).days
    n_td = len(daily)
    counts = {"daily_fvgs_formed": len(fvgs), "daily_fvgs_touched": setups, "eligible_setups": setups,
              "trading_days": n_td, "span_days": span_days}

    # ---- integrity checks on the setups themselves ----
    tt = touches[touches.touched]
    tap_day = pd.to_datetime(trading_day(pd.DatetimeIndex(pd.to_datetime(tt.touch_time_utc, utc=True)))).date
    integrity = {
        "taps_after_gap_confirmed": bool((tap_day > pd.to_datetime(tt.formation_date).dt.date.to_numpy()).all()),
        "one_first_touch_per_fvg": bool(tt.fvg_id.is_unique),
    }

    allm, fam_trades = [], {}
    for fam in FAMILIES:
        t = load_family(fam, setups)
        dup = t.duplicated(["strategy", "fvg_id"]).sum()
        integrity[f"{fam}_duplicate_trades_per_setup"] = int(dup)
        fam_trades[fam] = t
        rows = []
        for s, g in t.groupby("strategy", sort=False):
            rows.append({"family": fam, "report": FAMILIES[fam][0], "strategy": s,
                         "entry": g.entry.iat[0], "stop": g.stop.iat[0], "target": g.target.iat[0],
                         **metrics(g, span_days, n_td, setups, float(g.signals.iat[0]))})
        m = pd.DataFrame(rows)
        # multiple-testing: deflated Sharpe within the family (trials = combos with >= 30 trades)
        ok = m.trades >= MIN_TRADES
        var = m.loc[ok, "sharpe_per_trade_R"].var()
        trials = int(ok.sum())
        m["deflated_sharpe_prob"] = [round(deflated_sharpe(sr, n, sk, ku, var, trials), 3) if o else np.nan
                                     for sr, n, sk, ku, o in zip(m.sharpe_per_trade_R, m.trades, m.skew_R, m.kurt_R, ok)]
        m["trials_in_family"] = trials
        allm.append(m)
        print(fam, len(m), "combos", flush=True)
    M = pd.concat(allm, ignore_index=True)
    M["balance_score"] = (M.avg_R_ci_low * M.trades_per_month).round(3)    # pessimistic R per month
    M.to_csv(OUT / "metrics_every_combination.csv", index=False)

    # ---- White's reality check per report + walk-forward per family ----
    rc_rows, wf_rows, wf_picks = [], [], []
    for rep in (1, 2, 3):
        t = pd.concat([fam_trades[f] for f in FAMILIES if FAMILIES[f][0] == rep])
        t = t.assign(R=t.pnl_pts / t.stop_dist_pts, mon=pd.to_datetime(t.entry_time).dt.to_period("M"),
                     key=t.family + "::" + t.strategy)
        keep = t.groupby("key").size()
        keep = keep[keep >= MIN_TRADES].index
        mat = t[t.key.isin(keep)].pivot_table(index="mon", columns="key", values="R", aggfunc="sum", fill_value=0)
        full = pd.period_range(mat.index.min(), mat.index.max(), freq="M")
        mat = mat.reindex(full, fill_value=0)
        p = reality_check(mat.to_numpy())
        best = mat.mean().idxmax()
        rc_rows.append({"report": rep, "strategies_tested": mat.shape[1], "months": mat.shape[0],
                        "best_in_sample_strategy": best, "best_avg_R_per_month": round(mat[best].mean(), 2),
                        "reality_check_p_value": round(p, 4),
                        "meaning": "edge survives the search (p<0.05)" if p < 0.05 else "could be luck from searching"})
    for fam, t in fam_trades.items():
        picks, o = walk_forward(t)
        if len(o):
            mm = metrics(o, span_days, n_td, setups, float(setups))
            wf_rows.append({"family": fam, "report": FAMILIES[fam][0], "trades": mm["trades"], "avg_R": mm["avg_R"],
                            "avg_R_95ci": f"{mm['avg_R_ci_low']} to {mm['avg_R_ci_high']}",
                            "expectancy_usd": mm["expectancy_usd"], "net_profit_usd": mm["net_profit_usd"],
                            "win_rate_pct": mm["win_rate_pct"], "max_drawdown_usd": mm["max_drawdown_usd"],
                            "years_profitable": mm["years_profitable"]})
            wf_picks.append(picks.assign(family=fam))
    RC, WF, WFP = pd.DataFrame(rc_rows), pd.DataFrame(wf_rows), pd.concat(wf_picks, ignore_index=True)

    # ---- shortlist per report, overlap check and final ranking ----
    elig = M[(M.trades >= SMALL) & (M.oos_avg_R > 0) & (M.insample_avg_R > 0)
             & (M.years_profitable.str[0].astype(int) >= 4)]
    short = []
    for rep in (1, 2, 3):
        e = elig[elig.report == rep].copy()
        e["base"] = e.entry.str.replace(r"@.*", "", regex=True)
        e = e.sort_values("balance_score", ascending=False).drop_duplicates("base")   # one per entry model
        short.append(e.head(5))
    S = pd.concat(short, ignore_index=True)
    bench = M[(M.family == "T3_ict_single") & (M.strategy == "IFVG_5m | swing_+10 | liq_session")]
    S = pd.concat([S, bench], ignore_index=True).drop_duplicates(["family", "strategy"])
    ov = []
    for r in S.itertuples(index=False):
        t = fam_trades[r.family]
        g = t[t.strategy == r.strategy]
        g1 = one_position(g)
        mm = metrics(g1, span_days, n_td, setups, float(r.setups_with_signal))
        ov.append({"family": r.family, "strategy": r.strategy, "max_open_at_once": max_concurrent(g),
                   "trades_one_at_a_time": mm["trades"], "skipped_overlaps": len(g) - mm["trades"],
                   "avg_R_one_at_a_time": mm["avg_R"], "net_usd_one_at_a_time": mm["net_profit_usd"],
                   "max_drawdown_usd_one_at_a_time": mm["max_drawdown_usd"]})
        (OUT / "trades_shortlist").mkdir(exist_ok=True)
        fn = f"{r.family}__{r.strategy.replace(' | ', '__').replace('@', '_at_')}.csv"
        g.assign(kept_one_at_a_time=g.index.isin(g1.index)).to_csv(OUT / "trades_shortlist" / fn, index=False)
    OV = pd.DataFrame(ov)
    S = S.merge(OV, on=["family", "strategy"])
    S["oos_consistency"] = (S.oos_avg_R - (S.insample_avg_R - S.oos_avg_R).abs()).round(3)
    crit = {"Highest win rate": ("win_rate_pct", False), "Highest average realized RR": ("avg_realized_rr", False),
            "Highest trading frequency": ("trades_per_month", False),
            "Highest expectancy per trade (R)": ("avg_R", False),
            "Highest monthly expectancy ($)": ("monthly_expectancy_usd", False),
            "Lowest drawdown (in R)": ("max_drawdown_R", True),
            "Most consistent out-of-sample": ("oos_consistency", False),
            "Best overall balance": ("balance_score", False)}
    rank = []
    for c, (col, asc) in crit.items():
        x = S.sort_values(col, ascending=asc).head(5)
        for i, r in enumerate(x.itertuples(index=False), 1):
            rank.append({"criterion": c, "rank": i, "report": r.report, "family": r.family, "strategy": r.strategy,
                         "value": getattr(r, col), "trades": r.trades})
    RANK = pd.DataFrame(rank)
    S.to_csv(OUT / "shortlist_all_metrics.csv", index=False)
    RANK.to_csv(OUT / "final_ranking.csv", index=False)
    RC.to_csv(OUT / "multiple_testing_reality_check.csv", index=False)
    WF.to_csv(OUT / "walk_forward_results.csv", index=False)
    WFP.to_csv(OUT / "walk_forward_picks_per_year.csv", index=False)

    # monthly / yearly P&L for the shortlist
    mon = []
    for r in S.itertuples(index=False):
        t = fam_trades[r.family]
        g = t[t.strategy == r.strategy]
        mon.append(g.groupby(pd.to_datetime(g.entry_time).dt.to_period("M")).pnl_usd.agg(["sum", "size"])
                   .rename(columns={"sum": "pnl_usd", "size": "trades"}).reset_index()
                   .assign(family=r.family, strategy=r.strategy))
    pd.concat(mon).to_csv(OUT / "monthly_pnl_shortlist.csv", index=False)

    LA = lookahead_audit(adj, daily, touches, back_adjust(load_bars(es_dir))[0]) if audit else pd.DataFrame()
    LA.to_csv(OUT / "lookahead_truncation_audit.csv", index=False)
    flagged = M.groupby("report").same_minute_flagged_pct.describe()[["mean", "max"]].round(2).reset_index()
    pd.Series({**counts, **integrity}).to_csv(OUT / "counts_and_integrity_flags.csv")
    return {"M": M, "S": S, "RANK": RANK, "RC": RC, "WF": WF, "WFP": WFP, "LA": LA, "OV": OV,
            "counts": counts, "integrity": integrity, "flagged": flagged}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.max_rows", 300)
    for k in ("RC", "WF", "WFP", "LA", "OV", "RANK", "flagged"):
        print(f"\n== {k} ==")
        print(res[k].to_string(index=False))
    print(res["counts"], res["integrity"])
    cols = ["report", "family", "strategy", "trades", "win_rate_pct", "avg_realized_rr", "avg_R", "avg_R_ci_low",
            "expectancy_usd", "profit_factor", "trades_per_month", "monthly_expectancy_usd", "max_drawdown_usd",
            "max_drawdown_R", "max_consecutive_losses", "profitable_months_pct", "years_profitable",
            "insample_avg_R", "validation_avg_R", "oos_avg_R", "deflated_sharpe_prob", "balance_score",
            "same_minute_flagged_pct"]
    print(res["S"][cols].to_string(index=False))
