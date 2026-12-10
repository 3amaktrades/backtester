"""'A++' setups in the current plan (150k, flat by 4 PM): every combination of 1-4 conditions from direction,
market, normal/follower, session and gap size with at least 25 trades, ranked by R per trade.
Weekday and month are left out (too noisy). Pick period = entries before 2025, check = 2025-2026.
Warning: testing ~400 combinations and keeping the best always finds something that looks great by luck.
"""
from itertools import combinations, product

import pandas as pd

from backtester.studies import daily_fvg_plan_tweaks as pt
from backtester.studies.daily_fvg_gold import _streak

SRC = pt.EI / "flat_by_4pm" / "breakdowns" / "trades_with_labels.csv"
OUT = pt.EI / "flat_by_4pm" / "a_plus"
F = ["direction", "market", "normal_or_follower", "touch_session", "gap_size"]
SPLIT = pd.Timestamp("2025-01-01")


def stats(g, months):
    return {"trades": len(g), "trades_per_month": round(len(g) / months, 2), "green_pct": round(100 * (g.pnl_usd > 0).mean()),
            "avg_R": round(g.R.mean(), 2), "losing_streak": _streak(g.sort_values("exit_time").pnl_usd),
            "usd_per_month": round(g.pnl_usd.sum() / months)}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    T = pd.read_csv(SRC, parse_dates=["entry_time", "exit_time"]).dropna(subset=["gap_size"])
    T = T[T.gap_size != "nan"]
    m_all = (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44
    m_p, m_c = (SPLIT - pd.Timestamp("2021-12-05")).days / 30.44, (pd.Timestamp("2026-12-04") - SPLIT).days / 30.44
    rows = []
    for k in range(1, 5):
        for fs in combinations(F, k):
            for vals in product(*[sorted(T[f].unique()) for f in fs]):
                g = T
                for f, v in zip(fs, vals):
                    g = g[g[f] == v]
                if len(g) < 25:
                    continue
                p, c = g[g.entry_time < SPLIT], g[g.entry_time >= SPLIT]
                rows.append({"setup": " + ".join(map(str, vals)), "conditions": k, **stats(g, m_all),
                             "R_2022_24": round(p.R.mean(), 2), "trades_2022_24": len(p),
                             "R_2025_26": round(c.R.mean(), 2), "trades_2025_26": len(c),
                             "green_2022_24": round(100 * (p.pnl_usd > 0).mean()), "green_2025_26": round(100 * (c.pnl_usd > 0).mean())})
    R = pd.DataFrame(rows).sort_values("avg_R", ascending=False)
    R["held_both_periods"] = (R.R_2022_24 > 0.2) & (R.R_2025_26 > 0.2)
    R["picked_on_2022_24_rank"] = R.R_2022_24.rank(ascending=False, method="min")
    base = stats(T, m_all)
    pt._write(OUT, "A++ setups", __doc__, {"all_combos_25plus": R, "whole_plan": pd.DataFrame([base])})
    return R, base


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    R, b = run()
    print(b, len(R))
    print(R.head(25).to_string(index=False))
    print(R.sort_values("R_2022_24", ascending=False).head(8)[["setup", "trades", "avg_R", "R_2022_24", "R_2025_26"]].to_string(index=False))
