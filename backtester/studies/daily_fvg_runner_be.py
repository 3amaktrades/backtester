"""Runner rules for the adopted NQ + ES plan with follower trades (150k, 4 MNQ + 4 MES).

Half sells at 0.5R in every version. The runner:
  2R + breakeven     (current) stop moves to the entry after the half sells, target 2R;
  2R, no breakeven   runner keeps the original stop (gap edge) until 2R or the time exit;
  3R + breakeven / 3R, no breakeven: the same with a 3R target.
Example (NQ buy 18,080, stop 18,000): half sells at 18,120; with breakeven the runner's stop goes to 18,080, without
it stays at 18,000; the target is 18,240 (2R) or 18,320 (3R).
Same trades, entries and account rules as the follower study ($7,500 EOD trailing, $4,500 daily, skip risk > $3,500).
"""
from __future__ import annotations

from functools import partial
from pathlib import Path

import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_either_index as ei
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies.daily_fvg_first_touch import _md
from backtester.studies.daily_fvg_gold import _Instrument

OUT = Path("results/es_ym_daily_fvg/nq_and_es/either_index/runner_rules")
RULES = {"2R + breakeven (now)": (2.0, True), "2R, no breakeven": (2.0, False),
         "3R + breakeven": (3.0, True), "3R, no breakeven": (3.0, False)}


def normal_trades(m, keep_ids, target_r, be):
    path, pt, entries, level = ei.INFO[m]
    raw = load_bars(path)
    adj, _ = back_adjust(raw)
    f = pd.read_csv(entries)
    f = f[(f.level == level) | (f.get("setup", pd.Series(dtype=str)) == level)]
    f = f[f.touch_session.isin(mp.NIGHT) & f.fvg_id.isin(keep_ids)].drop_duplicates("fvg_id")
    with _Instrument(0.25, pt):
        L = mp.legs(adj, raw, f, runner=lambda fr, E, d: E + target_r * d, buf=0, breakeven=be)
        T = mp.size_trades(L, 3500, fixed=(4, 3500))
    T["entry_time"], T["exit_time"] = pd.to_datetime(T.entry_time), pd.to_datetime(T.exit_time)
    T["market"], T["pt"], T["R"] = m, pt, T.pnl_usd / T.risk_usd
    return T


def run(out_dir=OUT) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    span_m = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44
    nq = ne._load(ne.NQ_T, ne.NQ_E, "NQ", 2.0)
    es = ne._load(ne.ES_DIR / "trades_overnight_4_mes.csv", ne.ES_DIR / "entries.csv", "ES", 5.0)
    lead = {"NQ": ei.leader_taps(nq, ne.NQ_E, "S2"), "ES": ei.leader_taps(es, ne.ES_DIR / "entries.csv", "A_1m")}
    orig = mp.legs
    rows = []
    for name, (k, be) in RULES.items():
        parts = [normal_trades("NQ", set(nq.fvg_id), k, be), normal_trades("ES", set(es.fvg_id), k, be)]
        mp.legs = partial(orig, runner=lambda fr, E, d, k=k: E + k * d, breakeven=be)
        try:
            for leader, fol in (("NQ", "ES"), ("ES", "NQ")):
                parts.append(ei.follower_trades(lead[leader], lead[fol], fol)[0]["matched"])
        finally:
            mp.legs = orig
        T = pd.concat(parts)
        T.to_csv(out / f"trades_{name.split(' (')[0].replace(' ', '_').replace(',', '').replace('+', 'plus')}.csv", index=False)
        r = ne.account_row(name, T, span_m)
        r.update({"avg_R": round(T.R.mean(), 3), "runner_hit_target_pct": round(100 * (T.leg2_pts >= k * T.stop_pts - 0.01).mean(), 0)})
        rows.append(r)
    G = pd.DataFrame(rows)
    G.to_csv(out / "runner_rules.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# Runner rules (breakeven or not, 2R or 3R)\n\n```\n" + __doc__ + "```\n\n" + _md(G) + "\n")
    return {"G": G}


if __name__ == "__main__":
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    G = run()["G"]
    print(G[["plan", "trades", "green_pct", "avg_R", "runner_hit_target_pct", "usd_per_month", "worst_dip_usd",
             "worst_month_usd", "account_breaks", "longest_losing_streak", "green_months_pct", "usd_2022", "usd_2023",
             "usd_2024", "usd_2025", "usd_2026"]].to_string(index=False))
