"""First taps of 4H FVGs on NQ and ES with the current plan rules (see docs/STRATEGY_SPEC.md).

4H candles follow the futures day (New York time): 18-22, 22-02, 02-06, 06-10, 10-14, 14-17 (the last is 3 hours).
4H FVG: same 3-candle rule as the daily gap (bullish low(c3) > high(c1); bearish high(c3) < low(c1)). The gap
exists once c3 has closed; first tap = the first 1m bar after that which trades into it.
Trade: 1m IFVG after the tap (FVGs up to 4 h before the tap, inversion within 24 h, before a DAILY close beyond the
far edge), enter at the next 1m open +1 tick, stop at the 4H gap's far edge, part at 0.5R, breakeven, 2R runner,
flat by 4 PM ET, no entries 4-6 PM. Gap size in daily ranges uses the ATR of the last completed trading day
before c3's trading day. Followers: same rule as the daily plan (other index, own 1m IFVG, matched stop).
Sizes: 150k = 4 MNQ + 4 MES, 1 of 4 at 0.5R, skip risk > $3,500; 50k safer = 3 MNQ + 2 MES, 1 at 0.5R, skip > $1,000.
"Overlap" = a 4H trade on the same market and direction with an entry within 24 h of a daily-plan trade;
"same entry" = exactly the same entry minute (the same trade; dropped when the two plans are combined).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.sessions import NY, trading_day
from backtester.studies import daily_fvg_50k_flat_4pm as k50
from backtester.studies import daily_fvg_a_plus_size as aps
from backtester.studies import daily_fvg_either_index as ei
from backtester.studies import daily_fvg_flat_by_4pm as f4
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import daily_fvg_plan_tweaks as pt
from backtester.studies.daily_fvg_first_touch import build_daily, detect_daily_fvgs, first_touch
from backtester.studies.daily_fvg_gold import _Instrument
from backtester.studies.daily_fvg_ifvg import build_entries
from backtester.studies import daily_fvg_stops_targets as st

OUT = pt.EI / "flat_by_4pm" / "taps_4h"
MK = {"NQ": ("data/raw/NQ.v.0_ohlcv-1m", 2.0), "ES": ("data/raw/ES.v.0_ohlcv-1m", 5.0)}
SESS = ["asia", "london", "ny_premarket", "ny_am", "ny_lunch", "ny_pm"]
ACCTS = {"150k": (4, 4, 0.25, 3500, 7500, 4500, 7500, 150), "50k safer": (3, 2, 0.25, 1000, 2500, 1500, 1500, 50)}


def build_4h(adj):
    ny = adj.index.tz_convert(NY)
    hrs = ((np.asarray(ny.hour) - 18) % 24)
    blk = np.minimum(hrs // 4, 5)
    tday = np.asarray(trading_day(adj.index))
    key = pd.MultiIndex.from_arrays([tday, blk])
    g = adj.assign(i=np.arange(len(adj))).groupby(key)
    f = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
              first_i=("i", "first"), last_i=("i", "last"), n_bars=("i", "size"))
    f.index = adj.index[f.first_i.to_numpy()]
    return f.iloc[1:]


def taps_and_entries(m):
    f4._patch_loaders()
    raw = ei.load_bars(MK[m][0])
    adj, offset = ei.back_adjust(raw)
    daily = build_daily(adj)
    h4 = build_4h(adj)
    fv = detect_daily_fvgs(h4)
    t = first_touch(raw, adj, offset, h4, fv)
    t.insert(0, "fvg_id", np.arange(1, len(t) + 1))
    # formation date -> last completed trading day before c3's trading day (for the ATR)
    c3_td = trading_day(h4.index[fv.k_idx.to_numpy()])
    pos = daily.index.searchsorted(c3_td) - 1
    t["formation_date"] = [daily.index[p].date() for p in pos]
    with _Instrument(0.25, MK[m][1]):
        E, _ = build_entries(adj, daily, t, tfs=[1], multi=[])
    E = E[E.level == "A_1m"]
    return t, E, adj, raw


def own_trades(m, E, adj, raw):
    flat = f4._flat_legs(mp.legs)
    with _Instrument(0.25, MK[m][1]):
        L = flat(adj, raw, E, buf=0, runner=lambda fr, E_, d: E_ + 2 * d, breakeven=True)
        T = mp.size_trades(L, 1e9, fixed=(4, f4.NO_CAP))
    T["entry_time"], T["exit_time"] = pd.to_datetime(T.entry_time), pd.to_datetime(T.exit_time)
    T["exit1_time"] = pd.to_datetime(T.exit1_time)
    T = T.merge(E[["fvg_id", "direction", "size_pts", "atr"]], on="fvg_id")
    T["market"], T["pt"], T["kind"], T["follower_rule"] = m, MK[m][1], "own", ""
    return T


def followers(own, ents):
    """own: dict market -> own 4H trades (all sessions); leader = each own trade."""
    o_size = mp.size_trades
    mp.size_trades = lambda L, b, one_micro="skip", fixed=None: o_size(L, b, fixed=(4, f4.NO_CAP))
    o_legs = mp.legs
    flat = f4._flat_legs(o_legs)
    mp.legs = lambda adj, raw, fills, *a, **kw: flat(adj, raw, fills, *a, **{**kw, "breakeven": True,
                                                                             "runner": lambda fr, E, d: E + 2 * d})
    try:
        paths = {}
        for m in MK:
            p = OUT / f"entries_4h_{m.lower()}.csv"
            ents[m].to_csv(p, index=False)
            paths[m] = p
        lead = {m: ei.leader_taps(own[m].drop(columns=["direction", "atr"]), paths[m], "A_1m") for m in MK}
        parts = []
        for ld, fo in (("NQ", "ES"), ("ES", "NQ")):
            F = ei.follower_trades(lead[ld], lead[fo], fo)[0]["matched"]
            F = F.merge(lead[ld][["fvg_id", "direction", "size_pts", "atr_leader"]].rename(columns={"atr_leader": "atr"}),
                        on="fvg_id", how="left")
            parts.append(F.assign(kind="follower"))
    finally:
        mp.legs, mp.size_trades = o_legs, o_size
    return pd.concat(parts, ignore_index=True)


def account_rows(name, T, acct):
    nq, es, fr, cap, ml, daily, goal, mm = ACCTS[acct]
    k50.MAX_LOSS, k50.DAILY, k50.GOAL = ml, daily, goal
    S = aps.size(T.assign(a_plus=False).reset_index(drop=True), nq, es, fr, cap, daily, mm, "normal")
    span = {"full": 59.9, "pick": (k50.SPLIT - pd.Timestamp("2021-12-05")).days / 30.44,
            "check": (pd.Timestamp("2026-12-04") - k50.SPLIT).days / 30.44}
    r = {"plan": name, "account": acct}
    for p, g in (("full", S), ("pick", S[S.entry_time < k50.SPLIT]), ("check", S[S.entry_time >= k50.SPLIT])):
        if len(g) == 0:
            continue
        s = k50.summary("", g, span[p])
        keep = ("trades_per_month", "green_pct", "usd_per_month", "worst_dip_usd", "breaks", "years_green",
                "worst_month_usd") if p == "full" else ("usd_per_month", "breaks")
        r.update({f"{p}_{k}": s[k] for k in keep})
        if p == "full":
            r["full_avg_R"] = round(S.R.mean(), 3)
    k50.MAX_LOSS, k50.DAILY, k50.GOAL = 2500.0, 1500.0, 1500.0
    return r


def run(out_dir=OUT):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    own, ents, counts = {}, {}, []
    for m in MK:
        t, E, adj, raw = taps_and_entries(m)
        t.to_csv(out / f"first_taps_4h_{m.lower()}.csv", index=False)
        ents[m] = E
        own[m] = own_trades(m, E, adj, raw)
        counts.append({"market": m, "4h_gaps": len(t), "first_taps": int(t.touched.sum()), "1m_ifvg_entries": len(E)})
        print(m, counts[-1], flush=True)
    F = followers(own, ents)
    H = pd.concat([own["NQ"], own["ES"], F], ignore_index=True)
    for c in ("entry_time", "exit1_time", "exit_time"):
        H[c] = pd.to_datetime(H[c])
    H["gap_size"] = pd.cut(H.size_pts / H.atr, [0, 0.05, 0.15, np.inf], labels=["tiny <0.05", "small 0.05-0.15", "big >0.15"]).astype(str)
    H.to_csv(out / "trades_4h_all_sessions_uncapped.csv", index=False)
    D = pd.read_csv(f4.OUT / "all_trades_all_targets_uncapped.csv", parse_dates=["entry_time", "exit1_time", "exit_time"])
    D = D[(D.target == "2R") & D.breakeven].copy()
    # overlap with daily plan trades (direction of daily trades from the labelled breakdown file)
    lab = pd.read_csv(f4.OUT / "breakdowns" / "trades_with_labels.csv", parse_dates=["entry_time"])[["market", "entry_time", "direction"]]
    def overlap(r):
        x = lab[(lab.market == r.market) & (lab.direction == r.direction)]
        dt = (x.entry_time - r.entry_time).abs()
        return pd.Series({"overlap_24h": bool((dt <= pd.Timedelta(hours=24)).any()), "same_entry": bool((dt == pd.Timedelta(0)).any())})
    H = pd.concat([H, H.apply(overlap, axis=1)], axis=1)
    # session stats (150k sizing, own + followers by the tap session)
    rows = []
    for s in SESS + ["overnight (asia+london+premarket)", "all sessions"]:
        sel = H.touch_session.isin(SESS[:3]) if s.startswith("overnight") else (H.touch_session == s if s in SESS else H.touch_session.notna())
        g = H[sel]
        for fol in (False, True):
            gg = g if fol else g[g.kind == "own"]
            rows.append({"session": s, "followers": fol, **account_rows(f"4H {s}", gg, "150k")})
    by_sess = pd.DataFrame(rows)
    size_rows = [{"gap_size": k, **account_rows(f"4H overnight {k}", g, "150k")}
                 for k, g in H[H.touch_session.isin(SESS[:3])].groupby("gap_size")]
    good = by_sess[(by_sess.followers) & by_sess.session.isin(SESS)].sort_values("full_usd_per_month", ascending=False)
    good_s = [s for s in good.session if good.set_index("session").loc[s, "full_avg_R"] > 0.1
              and good.set_index("session").loc[s, "pick_usd_per_month"] > 0 and good.set_index("session").loc[s, "check_usd_per_month"] > 0]
    combos = []
    for acct in ACCTS:
        combos.append(account_rows("daily plan only (current)", D, acct))
        for lab_, sel in (("4H overnight only", H.touch_session.isin(SESS[:3])), ("4H all sessions", H.touch_session.notna()),
                          (f"4H good sessions only ({', '.join(good_s) or 'none'})", H.touch_session.isin(good_s))):
            add = H[sel & ~H.same_entry]
            combos.append(account_rows(lab_ + " (alone)", H[sel], acct))
            combos.append(account_rows("daily plan + " + lab_, pd.concat([D, add], ignore_index=True), acct))
    tabs = {"counts": pd.DataFrame(counts),
            "overlap_with_daily_plan": pd.DataFrame([{"4h_trades": len(H), "within_24h_of_a_daily_trade_pct": round(100 * H.overlap_24h.mean()),
                                                      "same_entry_as_a_daily_trade": int(H.same_entry.sum())}]),
            "by_session_150k": by_sess, "by_gap_size_overnight_150k": pd.DataFrame(size_rows), "plans": pd.DataFrame(combos)}
    pt._write(out, "First taps of 4H gaps", __doc__, tabs)
    return tabs


if __name__ == "__main__":
    pd.set_option("display.width", 400)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 80)
    for k, t in run().items():
        print(f"\n== {k} ==")
        print(t.to_string(index=False))
