"""Best setup with a 1-minute entry: 5m IFVG context, 1m trigger (NQ daily FVG first tap).

Example, bullish gap 18,000-18,100, price comes down from above:
  1. Tap: price trades into 18,100 for the first time.
  2. 5m context: a 5-minute candle closes above a bearish 5m FVG (the 5m IFVG, same rule as before).
     Optional extra: a 5m volume imbalance printed before it (the current best combo).
  3. 1m trigger, after that 5m candle closes (all within 24h of the tap and before a daily close below 18,000):
     M1_FVG    first bullish 1m FVG; buy limit at its top.
     M1_IFVG   price pulls back and makes a bearish 1m FVG, then a 1m candle closes above it; buy limit at its top.
     ZONE_MSS  price pulls back into the 5m IFVG zone (trades down to its top); then the first 1m close above
               the last 1m swing high formed before the pullback low; buy at the next 1m open.
     ZONE_CISD price pulls back into the 5m IFVG zone; then the first 1m close above the open of the run of
               down candles into the pullback low; buy at the next 1m open.
     B5_LIMIT  reference: plain buy limit at the top of the 5m IFVG (the current best entry).
  Stops (the user's swing stop):
     sw5  lowest low from the tap to the 5m inversion candle (the 5m swing), minus 5 or 10 pts.
     pb   lowest low of the pullback after the 5m inversion up to the 1m trigger (the 1m swing), minus 5/10 pts.
          Tighter. Orders are cancelled if price trades below the stop level before filling.
  Targets: nearest untaken session high/low (liq_session), previous day high (liq_pdh), 2R, 3R.
Costs and rules as before ($2.50/side PLACEHOLDER, 1 tick stop slippage, limits 1 tick through, stop first if both
hit in the same minute, 20-day time exit). Gap-condition filters (bigger gaps, overnight taps, not near the all-time
high) are reported separately with an out-of-sample check, because they were found on this same data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_final_reports import metrics
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs, first_touch
from backtester.studies.daily_fvg_ict_models import _fractal_hi
from backtester.studies.daily_fvg_ifvg import find_inversion, ltf_bars
from backtester.studies.daily_fvg_timing_liquidity import add_liquidity

T3 = Path("results/nq_daily_fvg/test3_ict_models")
COND = Path("results/nq_daily_fvg/gap_failure_conditions/taps_with_conditions.csv")
STOPS = [("+5", "swing", 5), ("+10", "swing", 10)]
TARGETS = [("liq_session", "col", "liq_session"), ("liq_pdh", "col", "liq_pdh"), ("2R", "r", 2), ("3R", "r", 3)]
MIN_STOP = 8.0      # a 1m stop smaller than this is not realistic on NQ (slippage); such trades are skipped


def _limit_fill(Lm, Om, s0, end, price, stop_lvl):
    seg = Lm[s0:end + 1]
    hit = np.flatnonzero(seg <= price - st.TICK)
    brk = np.flatnonzero(seg < stop_lvl)
    if not len(hit) or (len(brk) and brk[0] < hit[0]):
        return None, None
    f = s0 + int(hit[0])
    return f, min(price, Om[f])


def triggers(O, H, L, C, cb, top5, wend):
    """1m triggers after the 5m inversion closes at 1m index cb (bullish frame). Returns {name: (sclose, kind, price)}."""
    out = {}
    s = cb + 1
    if s + 3 > wend:
        return out
    # M1_FVG
    for k in range(s + 2, wend + 1):
        if L[k] > H[k - 2]:
            out["M1_FVG"] = (k, "limit", L[k])
            break
    # M1_IFVG: bearish 1m FVG formed after cb, then a close above its top
    B = {"h": H, "l": L, "c": C, "first": np.arange(len(H)), "last": np.arange(len(H))}
    res = find_inversion(B, 1, s, wend, s)
    if res is not None:
        out["M1_IFVG"] = (res[0], "limit", res[1])
    # zone pullback then 1m MSS / CISD
    touch = np.flatnonzero(L[s:wend + 1] <= top5)
    if len(touch):
        z = s + int(touch[0])
        fhi = _fractal_hi(H[:wend + 2])
        low_i = z
        mss = cisd = None
        for j in range(z + 1, wend + 1):
            if L[j] < L[low_i]:
                low_i = j
                continue
            if mss is None:
                c_ = np.flatnonzero(fhi[s - 30 if s > 30 else 0:low_i]) + (s - 30 if s > 30 else 0)
                if len(c_) and C[j] > H[c_[-1]]:
                    mss = j
            if cisd is None:
                r = low_i if C[low_i] < O[low_i] else low_i - 1
                if C[r] < O[r]:
                    a = r
                    while a - 1 >= s and C[a - 1] < O[a - 1]:
                        a -= 1
                    if C[j] > O[a]:
                        cisd = j
            if mss is not None and cisd is not None:
                break
        if mss is not None:
            out["ZONE_MSS"] = (mss, "market", None)
        if cisd is not None:
            out["ZONE_CISD"] = (cisd, "market", None)
    out["B5_LIMIT"] = (cb, "limit", top5)
    return out


def build(adj, daily, touches):
    o, h, l, c = (adj[x].to_numpy() for x in ("open", "high", "low", "close"))
    t_ns = adj.index.asi8
    n = len(adj)
    dfi, dli = daily["first_i"].to_numpy(), daily["last_i"].to_numpy()
    atr = st.daily_atr(daily)
    day_pos = {d.date(): i for i, d in enumerate(daily.index)}
    B5 = ltf_bars(adj, 5)
    fills, status = [], []
    for r in touches[touches.touched].itertuples(index=False):
        t0 = int(adj.index.searchsorted(pd.Timestamp(r.touch_time_utc)))
        sgn = 1 if r.direction == "bullish" else -1
        O, H, L, C = (o, h, l, c) if sgn == 1 else (-o, -l, -h, -c)
        far = r.bottom if sgn == 1 else -r.top
        k = int(np.searchsorted(dfi, t0, side="right") - 1)
        cap = dli[min(k + st.CAP_DAYS - 1, len(dli) - 1)] + 1
        inv = daily["close"].to_numpy()[k:] * sgn < far
        inv_bar = dli[k + int(np.argmax(inv))] if inv.any() else n - 1
        wend = min(int(np.searchsorted(t_ns, t_ns[t0] + 1440 * 60_000_000_000)) - 1, inv_bar, n - 1)
        lb = int(np.searchsorted(t_ns, t_ns[t0] - 240 * 60_000_000_000))
        res = find_inversion(B5, sgn, t0, wend, lb)
        if res is None:
            status.append({"fvg_id": r.fvg_id, "reason": "no_5m_inversion"})
            continue
        cb, top5, _ = res
        sw5 = float(L[t0:cb + 1].min())
        base = {"fvg_id": r.fvg_id, "direction": r.direction, "sgn": sgn, "touch_session": r.touch_session,
                "cap": cap, "far": far, "atr": atr[day_pos[pd.Timestamp(r.formation_date).date()]],
                "size_pts": r.size_pts, "ifvg5_bar": cb}
        trig = triggers(O, H, L, C, cb, top5, wend)
        for name in ("M1_FVG", "M1_IFVG", "ZONE_MSS", "ZONE_CISD", "B5_LIMIT"):
            if name not in trig:
                status.append({"fvg_id": r.fvg_id, "model": name, "reason": "no_1m_trigger"})
                continue
            sb, kind, price = trig[name]
            if sb >= wend:
                status.append({"fvg_id": r.fvg_id, "model": name, "reason": "no_1m_trigger"})
                continue
            pb = float(L[cb + 1:sb + 1].min()) if sb > cb else sw5
            for sname, lvl in (("sw5", sw5), ("pb", pb)):
                if name == "B5_LIMIT" and sname == "pb":
                    continue
                if L[cb + 1:sb + 1].min(initial=np.inf) < sw5 and sname == "sw5":
                    status.append({"fvg_id": r.fvg_id, "model": f"{name}|{sname}", "reason": "swing_broken_first"})
                    continue
                if kind == "market":
                    f, px = sb + 1, O[sb + 1] + st.TICK
                else:
                    if price <= lvl:
                        status.append({"fvg_id": r.fvg_id, "model": f"{name}|{sname}", "reason": "invalid"})
                        continue
                    f, px = _limit_fill(L, O, sb + 1, wend, price, lvl)
                if f is None or f >= cap or px <= lvl:
                    status.append({"fvg_id": r.fvg_id, "model": f"{name}|{sname}", "reason": "no_fill_or_invalid"})
                    continue
                status.append({"fvg_id": r.fvg_id, "model": f"{name}|{sname}", "reason": "filled"})
                fills.append({**base, "level": f"{name}|{sname}", "model": name, "stop_ref": sname,
                              "fill_bar": f, "entry": px, "swing": lvl, "signal_bar": sb,
                              "minutes_5m_to_entry": (t_ns[f] - t_ns[cb]) / 60e9})
    return pd.DataFrame(fills), pd.DataFrame(status)


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir="results/nq_daily_fvg/test_1m_entry") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    fvgs = detect_daily_fvgs(daily)
    touches = first_touch(raw, adj, offset, daily, fvgs)
    touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
    setups = int(touches.touched.sum())
    span = (adj.index[-1] - adj.index[0]).days
    fills, status = build(adj, daily, touches)
    fills = add_liquidity(fills, adj, daily, fvgs)
    # volume imbalance (5m) before the 5m inversion: from the Test 3 signal file
    ss = pd.read_csv(T3 / "signal_status_per_setup.csv")
    vi = ss[ss.model == "VOLUME_IMB_5m"].dropna(subset=["signal_bar"]).set_index("fvg_id").signal_bar
    fills["vi_first"] = fills.fvg_id.map(vi).le(fills.ifvg5_bar).fillna(False).to_numpy()
    fills.to_csv(out / "entries.csv", index=False)
    status.to_csv(out / "status_per_setup.csv", index=False)
    tr = st.simulate(adj, raw, fills, stops=STOPS, targets=TARGETS)
    tr["stop"] = tr.entry.str.split("|").str[1] + "_" + tr.stop
    tr = tr.merge(fills[["fvg_id", "level", "vi_first", "fill_bar", "entry"]].rename(
        columns={"level": "entry", "entry": "entry_px"}), on=["fvg_id", "entry"])
    tr = tr[tr.stop_dist_pts >= MIN_STOP]
    cond = pd.read_csv(COND)[["fvg_id", "gap_size_vs_atr", "pct_below_ATH", "touch_session", "news_day"]] \
        .rename(columns={"touch_session": "tap_session"})
    tr = tr.merge(cond, on="fvg_id", how="left")
    tr["model"] = tr.entry.str.split("|").str[0]
    tr.to_parquet(out / "all_trades.parquet", index=False)

    filters = {
        "all taps": np.ones(len(tr), bool),
        "volume imbalance first": tr.vi_first.to_numpy(),
        "no small gaps": (tr.gap_size_vs_atr != "small gap").to_numpy(),
        "overnight tap (not 09:30-16:00)": ~tr.tap_session.isin(["ny_am", "ny_lunch", "ny_pm"]).to_numpy(),
        "not within 3% of ATH": (tr.pct_below_ATH > 3).to_numpy(),
        "no small gaps + overnight tap": ((tr.gap_size_vs_atr != "small gap")
                                          & ~tr.tap_session.isin(["ny_am", "ny_lunch", "ny_pm"])).to_numpy(),
        "volume imbalance first + no small gaps": (tr.vi_first & (tr.gap_size_vs_atr != "small gap")).to_numpy(),
    }
    rows = []
    for fname, mask in filters.items():
        x = tr[mask]
        for (m, s_, t_), g in x.groupby(["model", "stop", "target"]):
            if len(g) < 30:
                continue
            mm = metrics(g, span, len(daily), setups, float(setups))
            rows.append({"filter": fname, "entry_model": m, "stop": s_, "target": t_, **mm})
    G = pd.DataFrame(rows)
    G["median_stop_pts"] = [tr[(tr.model == m) & (tr.stop == s_) & (tr.target == t_)].stop_dist_pts.median()
                            for m, s_, t_ in zip(G.entry_model, G.stop, G.target)]
    G.to_csv(out / "all_combinations.csv", index=False)
    cols = ["filter", "entry_model", "stop", "target", "trades", "trades_per_month", "win_rate_pct", "avg_R",
            "avg_R_ci_low", "expectancy_usd", "profit_factor", "net_profit_usd", "max_drawdown_usd",
            "max_consecutive_losses", "median_stop_pts", "insample_avg_R", "validation_avg_R", "oos_avg_R",
            "years_profitable"]
    robust = G[(G.trades >= 60) & (G.insample_avg_R > 0) & (G.validation_avg_R > 0) & (G.oos_avg_R > 0)
               & (G.avg_R_ci_low > 0)]
    tabs = {
        "all_taps_by_entry_stop_target": G[G["filter"] == "all taps"].sort_values("avg_R", ascending=False)[cols],
        "robust_every_period_positive": robust.sort_values("avg_R_ci_low", ascending=False).head(30)[cols],
        "best_per_filter": G[G.trades >= 60].sort_values("avg_R", ascending=False).groupby("filter").head(5)[cols],
    }
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Best setup with a 1-minute entry\n\n```\n" + __doc__ + "```\n\n")
        fh.write(f"{setups} first taps; {fills.fvg_id.nunique()} had a 5m inversion. "
                 f"Stops under {MIN_STOP:.0f} pts are skipped as unrealistic.\n\n")
        for k, t in tabs.items():
            t.to_csv(out / f"{k}.csv", index=False)
            fh.write(f"## {k}\n\n{_md(t)}\n\n")
    return {"G": G, "tabs": tabs, "trades": tr}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 300)
    pd.set_option("display.max_rows", 300)
    for k, v in res["tabs"].items():
        print(f"\n== {k} ==")
        print(v.head(40).to_string(index=False))
