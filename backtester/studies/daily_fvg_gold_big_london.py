"""Gold: only BIG daily gaps (bigger than 0.35 x the daily ATR) first tapped in LONDON (00:00-07:00 New York).

Same setup as before: 1m IFVG, buy at the next 1-minute open, half at 0.5R, stop to breakeven, rest to 2R
(targets measured from the real stop). Stops tested: at the far edge, and 2 / 5 / 10 / 15 / 20 gold points past it.
Example: big gold gap 2,000-2,012 (daily ATR 30, so 12 > 10.5), tapped at 03:00 New York: buy 2,010, stop 2,000
(edge) or 1,995 (+5). Sized with 4 MGC ($10/pt) on the 150k account rules, skip if risk > $3,500.
Also shown for comparison: big gaps tapped in any session, all overnight gold taps, and the NQ final plan.
Warning: there are few trades in this filter, see the trades column.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies.daily_fvg_first_touch import _md
from backtester.studies.daily_fvg_gold import CAP, GC_TICK, MGC_PT, MICROS, NQ_TRADES, R, _Instrument, stats

BIG = 0.35


def run(out_dir=R / "big_gaps_london") -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_bars("data/raw/GC.v.0_ohlcv-1m")
    adj, _ = back_adjust(raw)
    span_m = (adj.index[-1] - adj.index[0]).days / 30.44
    fills = pd.read_csv(R / "basic_idea_mgc/entries.csv")
    fills["gap_vs_atr"] = fills.size_pts / fills.atr
    big = fills[fills.gap_vs_atr > BIG]
    groups = {"big gaps, London taps": big[big.touch_session == "london"],
              "big gaps, overnight taps": big[big.touch_session.isin(mp.NIGHT)],
              "big gaps, any session": big}
    rows = []
    with _Instrument(GC_TICK, MGC_PT):
        for gname, f in groups.items():
            for buf in (0, 2, 5, 10, 15, 20):
                L = mp.legs(adj, raw, f, buf=buf)
                T = mp.size_trades(L, CAP, fixed=(MICROS, CAP))
                if T.empty:
                    continue
                tag = f"{gname.replace(' ', '_').replace(',', '')}_stop+{buf}"
                T.to_csv(out / f"trades_{tag}.csv", index=False)
                rows.append({"stop_past_edge_gold_pts": buf, **stats(T, span_m, f"GOLD {gname}")})
        base = pd.read_csv(R / "basic_idea_mgc/trades_overnight_4_mgc.csv", parse_dates=["entry_time", "exit_time"])
        rows.append({"stop_past_edge_gold_pts": 0, **stats(base, span_m, "GOLD all overnight taps (earlier test)")})
    nq = pd.read_csv(NQ_TRADES, parse_dates=["entry_time", "exit_time"])
    rows.append({"stop_past_edge_gold_pts": None, **stats(nq, span_m, "NQ final plan (4 MNQ, overnight, edge stop)")})
    G = pd.DataFrame(rows)
    G.to_csv(out / "results.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Gold: big gaps tapped in London\n\n```\n" + __doc__ + "```\n\n" + _md(G) + "\n")
    return {"G": G}


if __name__ == "__main__":
    pd.set_option("display.width", 400)
    pd.set_option("display.max_columns", 40)
    G = run()["G"]
    print(G[["market", "stop_past_edge_gold_pts", "trades", "green_pct", "avg_R_per_trade", "usd_per_month",
             "longest_losing_streak", "worst_dip_usd", "account_breaks", "median_risk_usd", "years_profitable",
             "usd_2021", "usd_2022", "usd_2023", "usd_2024", "usd_2025", "usd_2026"]].to_string(index=False))
