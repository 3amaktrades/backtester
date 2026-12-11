"""Summarise results/cam_open_reversal/test_plan/trades_*.csv into summary.md and summary.csv.

    python -m strategies.report_cam_variants
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from strategies.run_cam_variants import OUT, VARIANTS

MONTHS = 60.0          # Dec 2021 to Dec 2026


def stats(r: pd.Series, months: float | None = None) -> dict:
    if not len(r):
        return {"trades": 0}
    cum = r.cumsum()
    out = {"trades": len(r), "win_rate_%": round(100 * (r > 0).mean(), 1), "avg_R": round(r.mean(), 3),
           "total_R": round(r.sum(), 1), "worst_drawdown_R": round((cum - cum.cummax().clip(lower=0)).min(), 1)}
    if months:
        out["trades_per_month"] = round(len(r) / months, 1)
    return out


def main() -> None:
    rows, years, md = [], [], []
    for name in VARIANTS:
        f = OUT / f"trades_{name}.csv"
        if not f.exists():
            continue
        t = pd.read_csv(f, parse_dates=["entry_time"])
        if t.empty:
            rows.append({"version": name, "trades": 0})
            continue
        y = t.entry_time.dt.year
        recap = (t.entry_time >= "2026-03-01") & (t.entry_time < "2026-10-01")
        rows.append({"version": name, **stats(t.r_net, MONTHS),
                     "avg_R_breakeven_at_1R": round(t.r_be.mean(), 3),
                     "avg_R_2022_24": round(t.r_net[y.between(2022, 2024)].mean(), 3),
                     "avg_R_2025_26": round(t.r_net[y >= 2025].mean(), 3),
                     "avg_R_without_Mar_Sep_2026": round(t.r_net[~recap].mean(), 3),
                     "trades_Mar_Sep_2026": int(recap.sum()),
                     "avg_R_Mar_Sep_2026": round(t.r_net[recap].mean(), 3) if recap.any() else None,
                     "avg_R_long": round(t.r_net[t.side == "long"].mean(), 3),
                     "avg_R_short": round(t.r_net[t.side == "short"].mean(), 3),
                     "median_stop_points": round(t.stop_points.median(), 1)})
        for yr, g in t.groupby(y):
            years.append({"version": name, "year": yr, **stats(g.r_net)})
    s, yd = pd.DataFrame(rows), pd.DataFrame(years)
    s.to_csv(OUT / "summary.csv", index=False)
    yd.to_csv(OUT / "by_year.csv", index=False)
    md.append("# Open reversal test plan: results (NQ, confirmed by ES, Dec 2021 to Dec 2026, after costs)\n")
    md.append("```\n" + s.T.to_string(header=False) + "\n```")
    md.append("\n## By year\n")
    md.append("```\n" + yd.to_string(index=False) + "\n```")
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
