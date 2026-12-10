"""Take BOTH indices whenever either NQ or ES makes an (overnight) first tap of a daily FVG.

Example (Dec 3 2026): NQ taps its bullish daily gap at 7:49; ES stops 6 pts above its own gap. The current plan
trades only NQ. Here ES is also traded ("follower"):
  - entry: ES's own 1m IFVG (bullish) within 24h of NQ's tap, buy at the next 1-minute open;
  - stop, two versions:
      swing   = 1 tick under ES's lowest price between NQ's tap and the IFVG candle;
      matched = as far below the entry as the leader's gap is tall, in daily ranges
                (leader gap size / leader ATR x follower ATR; known at the leader's tap, no look-ahead);
  - half at 0.5R, stop to breakeven, rest at 2R; 4 micros; skip if risk > $3,500.
No follower trade when the follower has its own first-tap trade in the same direction within 24h (it is already in
the plan). Same 150k account rules as before.
Also shown: the other reading of the question, "take every first tap on both, in ANY session" (no overnight filter).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies.daily_fvg_first_touch import _md, build_daily
from backtester.studies.daily_fvg_gold import _Instrument
from backtester.studies.daily_fvg_ifvg import build_entries
from backtester.studies.daily_fvg_second_taps import summ

OUT = Path("results/es_ym_daily_fvg/nq_and_es/either_index")
INFO = {"NQ": ("data/raw/NQ.v.0_ohlcv-1m", 2.0, ne.NQ_E, "S2"),
        "ES": ("data/raw/ES.v.0_ohlcv-1m", 5.0, ne.ES_DIR / "entries.csv", "A_1m")}


def leader_taps(T, entries, level):
    E = pd.read_csv(entries)
    E = E[(E.level == level) | (E.get("setup", pd.Series(dtype=str)) == level)].drop_duplicates("fvg_id")
    x = T.merge(E[["fvg_id", "direction", "minutes_tap_to_entry", "atr"]], on="fvg_id", suffixes=("", "_e"))
    x["tap_utc"] = (x.entry_time.dt.tz_localize("America/New_York").dt.tz_convert("UTC")
                    - pd.to_timedelta(x.minutes_tap_to_entry, unit="m"))
    x["atr_leader"] = x["atr_e"] if "atr_e" in x else x["atr"]
    return x


def follower_trades(leader, own, m, base_atr_col="atr_leader"):
    path, pt, _, _ = INFO[m]
    raw = load_bars(path)
    adj, _ = back_adjust(raw)
    daily = build_daily(adj)
    own_taps = own[["tap_utc", "direction"]]
    keep = []
    for r in leader.itertuples(index=False):
        same = own_taps[(own_taps.direction == r.direction) & ((own_taps.tap_utc - r.tap_utc).abs() <= pd.Timedelta(hours=24))]
        if len(same):
            continue
        fd = adj.index[adj.index.searchsorted(r.tap_utc)]
        day = daily.index[daily.index.searchsorted(pd.Timestamp(fd.tz_convert("America/New_York").date()), side="right") - 1].date()
        keep.append({"fvg_id": int(r.fvg_id), "touched": True, "touch_time_utc": r.tap_utc, "direction": r.direction,
                     "touch_session": r.touch_session, "formation_date": day, "size_pts": np.nan,
                     "top": 1e9 if r.direction == "bearish" else -1e9, "bottom": 1e9 if r.direction == "bearish" else -1e9,
                     "leader_gap_pts": r.size_pts, "leader_atr": getattr(r, base_atr_col)})
    taps = pd.DataFrame(keep)
    with _Instrument(0.25, pt):
        fills, _ = build_entries(adj, daily, taps, tfs=[1], multi=[])
        fills = fills[fills.level == "A_1m"].merge(taps[["fvg_id", "leader_gap_pts", "leader_atr"]], on="fvg_id")
        out = {}
        for rule, far, buf in (("swing", fills.swing, 0.25),
                               ("matched", fills.entry - fills.leader_gap_pts / fills.leader_atr * fills.atr, 0.0)):
            L = mp.legs(adj, raw, fills.assign(far=far), buf=buf)
            T = mp.size_trades(L, 3500, fixed=(4, 3500))
            T["entry_time"], T["exit_time"] = pd.to_datetime(T.entry_time), pd.to_datetime(T.exit_time)
            T["market"], T["pt"], T["R"], T["follower_rule"] = m, pt, T.pnl_usd / T.risk_usd, rule
            out[rule] = T
    return out, len(taps), len(fills)


def run(out_dir=OUT) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    span_m = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44
    nq = ne._load(ne.NQ_T, ne.NQ_E, "NQ", 2.0)
    es = ne._load(ne.ES_DIR / "trades_overnight_4_mes.csv", ne.ES_DIR / "entries.csv", "ES", 5.0)
    base = pd.concat([nq, es])
    lead = {"NQ": leader_taps(nq, ne.NQ_E, "S2"), "ES": leader_taps(es, ne.ES_DIR / "entries.csv", "A_1m")}
    fol, funnel = {}, []
    for leader, follower in (("NQ", "ES"), ("ES", "NQ")):
        o, n_taps, n_fills = follower_trades(lead[leader], lead[follower], follower)
        for rule, T in o.items():
            T.to_csv(out / f"{follower.lower()}_follows_{leader.lower()}_{rule}.csv", index=False)
            fol.setdefault(rule, []).append(T)
        funnel.append({"leader": leader, "follower": follower, "leader_trades": len(lead[leader]),
                       "follower_had_no_own_tap": n_taps, "follower_1m_ifvg_entries": n_fills})
    rows, acct = [], [ne.account_row("current plan (own taps only)", base, span_m)]
    for rule, parts in fol.items():
        F = pd.concat(parts)
        for m in ("NQ", "ES"):
            rows.append({"follower": m, "stop": rule, **summ(F[F.market == m], span_m, "")})
        rows.append({"follower": "both", "stop": rule, **summ(F, span_m, "")})
        acct.append(ne.account_row(f"+ follower trades, stop {rule}", pd.concat([base, F]), span_m))
    # other reading: every first tap on both, any session
    nq_all = ne._load(Path("results/es_ym_daily_fvg/nq_and_es/either_index/nq_all_taps_4_mnq.csv"), ne.NQ_E, "NQ", 2.0) \
        if (out / "nq_all_taps_4_mnq.csv").exists() else None
    if nq_all is None:
        raw = load_bars(INFO["NQ"][0])
        adj, _ = back_adjust(raw)
        E = pd.read_csv(ne.NQ_E)
        E = E[E.setup == "S2"].drop_duplicates("fvg_id")
        L = mp.legs(adj, raw, E, buf=0)
        mp.size_trades(L, 3500, fixed=(4, 3500)).to_csv(out / "nq_all_taps_4_mnq.csv", index=False)
        nq_all = ne._load(out / "nq_all_taps_4_mnq.csv", ne.NQ_E, "NQ", 2.0)
    es_all = ne._load(ne.ES_DIR / "trades_all_taps_4_mes.csv", ne.ES_DIR / "entries.csv", "ES", 5.0)
    acct.append(ne.account_row("every first tap, any session (NQ + ES)", pd.concat([nq_all, es_all]), span_m))
    tabs = {"funnel": pd.DataFrame(funnel), "follower_trades_on_their_own": pd.DataFrame(rows).drop(columns="group"),
            "one_150k_account": pd.DataFrame(acct)}
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Trade both indices when either taps its daily gap\n\n```\n" + __doc__ + "```\n\n")
        for k, t in tabs.items():
            t.to_csv(out / f"{k}.csv", index=False)
            fh.write(f"## {k}\n\n{_md(t)}\n\n")
    return tabs


if __name__ == "__main__":
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    for k, t in run().items():
        print(f"\n== {k} ==")
        print(t.to_string(index=False))
