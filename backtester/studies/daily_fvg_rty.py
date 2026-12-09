"""The final plan on RTY (Russell 2000, traded with M2K micros, $5/pt, tick 0.10), compared with NQ and ES,
and RTY added to NQ + ES on one 150k account.

Same rules as NQ/ES (see daily_fvg_gold / daily_fvg_nq_es): overnight first taps of daily FVGs, 1m IFVG, buy at the
next 1-minute open, stop at the gap's far edge, half at 0.5R then breakeven, rest at 2R, 4 micros, skip if risk
> $3,500, $7,500 end-of-day trailing max loss (open drawdown counted), $4,500 daily limit.
Commission PLACEHOLDER $0.62/side per micro. Raw bounce stats in daily-ATR units (daily_fvg_bounce_compare).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from backtester.studies import daily_fvg_bounce_compare as bc
from backtester.studies import daily_fvg_gold as g
from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies.daily_fvg_es_ym import overlap
from backtester.studies.daily_fvg_first_touch import _md

OUT = Path("results/rty_daily_fvg")
RTY = "data/raw/RTY.v.0_ohlcv-1m"


def run(out_dir=OUT) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    basic = g.run(data_dir=RTY, out_dir=out / "basic_idea", tick=0.10, pt=5.0, label="RTY", micro="M2K")["G"]
    span_m = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44
    nq = ne._load(ne.NQ_T, ne.NQ_E, "NQ", 2.0)
    es = ne._load(ne.ES_DIR / "trades_overnight_4_mes.csv", ne.ES_DIR / "entries.csv", "ES", 5.0)
    rty = ne._load(out / "basic_idea/trades_overnight_4_m2k.csv", out / "basic_idea/entries.csv", "RTY", 5.0)
    three = pd.concat([nq, es, rty])
    tabs = {"basic_setup": basic}
    for by in ("year", "touch_session", "gap_size", "weekday"):
        t = three.groupby([by, "market"], observed=True).apply(ne._agg, include_groups=False).unstack("market")
        t.columns = [f"{m}_{c}" for c, m in t.columns]
        t = t[[c for m in ("NQ", "ES", "RTY") for c in t.columns if c.startswith(m + "_")]]
        if by == "weekday":
            t = t.reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])
        if by == "touch_session":
            t = t.reindex(["asia", "london", "ny_premarket"])
        tabs[f"by_{by}"] = t.reset_index()
    tabs["one_150k_account"] = pd.DataFrame([
        ne.account_row("NQ only (4 MNQ)", nq, span_m), ne.account_row("RTY only (4 M2K)", rty, span_m),
        ne.account_row("NQ + ES (4 MNQ + 4 MES)", pd.concat([nq, es]), span_m),
        ne.account_row("NQ + ES + RTY (4 + 4 + 4)", three, span_m),
        ne.account_row("NQ + RTY (4 MNQ + 4 M2K)", pd.concat([nq, rty]), span_m)])
    ov = []
    for name, other in (("NQ", nq), ("ES", es)):
        x, s = overlap(other.sort_values("entry_time"), rty)
        ov.append({"rty_vs": name, **s})
    tabs["rty_open_at_same_time"] = pd.DataFrame(ov)
    tabs["bounce_overall"] = None
    b = bc.run(out_dir=out / "bounce", markets={"NQ": "data/raw/NQ.v.0_ohlcv-1m", "ES": "data/raw/ES.v.0_ohlcv-1m",
                                                 "RTY": RTY})
    tabs["bounce_overall"], tabs["bounce_tap_time"], tabs["bounce_gap_size"] = b["overall"], b["tap_time"], b["gap_size"]
    tabs["bounce_session"] = b["touch_session"]
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# RTY (M2K) vs NQ and ES\n\n```\n" + __doc__ + "```\n\n")
        for k, t in tabs.items():
            t.to_csv(out / f"{k}.csv", index=False)
            fh.write(f"## {k}\n\n{_md(t.T.reset_index() if k == 'basic_setup' else t)}\n\n")
    return tabs


if __name__ == "__main__":
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 40)
    for k, t in run().items():
        print(f"\n== {k} ==")
        if k == "basic_setup":
            print(t.T.to_string())
        elif k.startswith("bounce"):
            print(t[[c for c in t.columns if c in ("market", "tap_time", "touch_session", "gap_size", "taps",
                     "tap_day_held_pct", "bounced_0.25_ATR_pct", "bounced_0.5_ATR_pct", "bounced_1.0_ATR_pct")]].to_string(index=False))
        else:
            print(t.to_string(index=False))
