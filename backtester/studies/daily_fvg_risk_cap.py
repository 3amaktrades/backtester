"""Smaller maximum risk per trade for the NQ + ES first-tap plan (4 MNQ + 4 MES, one 150k account).

Current rule: skip a trade if the 4 micros would risk more than $3,500 (stop at the gap's far edge).
Tested: skip above $3,000 / $2,500 / $2,000 / $1,500 / $1,250 / $1,000 / $750.
In points (4 micros): NQ $1,000 = stop of about 125 pts; ES $1,000 = stop of about 50 pts.
Example: NQ buy 18,080 with stop 17,900 (180 pts) risks 180 x $2 x 4 = $1,440 + costs; a $1,250 cap skips it.
Same account rules as before ($7,500 EOD trailing max loss with open drawdown, $4,500 daily limit).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies.daily_fvg_first_touch import _md

OUT = Path("results/es_ym_daily_fvg/nq_and_es/risk_cap")
CAPS = [3500, 3000, 2500, 2000, 1500, 1250, 1000, 750]


def run(out_dir=OUT) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    span_m = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44
    nq = ne._load(ne.NQ_T, ne.NQ_E, "NQ", 2.0)
    es = ne._load(ne.ES_DIR / "trades_overnight_4_mes.csv", ne.ES_DIR / "entries.csv", "ES", 5.0)
    rows = []
    for cap in CAPS:
        a, b = nq[nq.risk_usd <= cap], es[es.risk_usd <= cap]
        r = ne.account_row(f"skip if risk > ${cap:,}", pd.concat([a, b]), span_m)
        r.update({"cap_usd": cap, "nq_trades": len(a), "es_trades": len(b),
                  "avg_R": round(pd.concat([a, b]).R.mean(), 3),
                  "nq_max_stop_pts": int(cap // 8), "es_max_stop_pts": int(cap // 20),
                  "nq_usd_per_month": round(a.pnl_usd.sum() / span_m, 0),
                  "es_usd_per_month": round(b.pnl_usd.sum() / span_m, 0),
                  "skipped_trades_total_usd": round(nq[nq.risk_usd > cap].pnl_usd.sum() + es[es.risk_usd > cap].pnl_usd.sum(), 0)})
        rows.append(r)
    G = pd.DataFrame(rows)
    G.to_csv(out / "risk_caps.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Smaller max risk per trade (NQ + ES plan)\n\n```\n" + __doc__ + "```\n\n" + _md(G) + "\n")
    return {"G": G}


if __name__ == "__main__":
    pd.set_option("display.width", 300)
    G = run()["G"]
    print(G[["cap_usd", "nq_max_stop_pts", "es_max_stop_pts", "trades", "nq_trades", "es_trades", "trades_per_month",
             "green_pct", "avg_R", "usd_per_month", "nq_usd_per_month", "es_usd_per_month", "worst_dip_usd",
             "account_breaks", "longest_losing_streak", "worst_month_usd", "skipped_trades_total_usd",
             "usd_2022", "usd_2023", "usd_2024", "usd_2025", "usd_2026"]].to_string(index=False))
