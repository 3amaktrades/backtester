"""Bigger size on A++ trades only (bearish gap + Asia tap + big gap > 0.35 x daily range), normal size otherwise.
Plan: flat by 4 PM, followers on, 2R runner with breakeven (followers take the leader's direction/size labels).
A++ sizing:
  normal      same as every other trade
  2x          double micros (cut back so the trade risks no more than the daily loss limit)
  full port   as many micros as fit inside the daily loss limit ($1,500 on 50k, $4,500 on 150k), capped at the
              firm's contract limit (50 micros on 50k, 150 on 150k). Trades the normal plan skips for being too big
              are taken too when at least 1 micro fits.
Same partial split as the base plan (rounded to whole micros). Accounts: 50k $2,500 EOD trailing / $1,500 daily;
150k $7,500 / $4,500. Each sizing also checked as fresh accounts started every month (reach the buffer first or break).
"""
import numpy as np
import pandas as pd

from backtester.studies import daily_fvg_50k_flat_4pm as k50
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import daily_fvg_nq_es as ne
from backtester.studies import daily_fvg_plan_tweaks as pt
from backtester.studies.daily_fvg_plan_breakdowns import gaps

OUT = pt.EI / "flat_by_4pm" / "a_plus" / "size_up"
ACCTS = {"50k safer (3 MNQ + 2 MES)": (3, 2, 0.25, 1000, 2500, 1500, 1500, 50),
         "50k best (4 MNQ + 3 MES)": (4, 3, 0.5, 1500, 2500, 1500, 1500, 50),
         "150k (4 MNQ + 4 MES)": (4, 4, 0.25, 3500, 7500, 4500, 7500, 150)}


def labels(A):
    g_nq, g_es = gaps(ne.NQ_E, "S2"), gaps(ne.ES_DIR / "entries.csv", "A_1m")
    use_nq = ((A.market == "NQ") & (A.kind == "own")) | ((A.market == "ES") & (A.kind == "follower"))
    info = pd.concat([g_nq.reindex(A.fvg_id[use_nq]).set_axis(A.index[use_nq]),
                      g_es.reindex(A.fvg_id[~use_nq]).set_axis(A.index[~use_nq])]).sort_index()
    A = A.join(info)
    A["a_plus"] = (A.direction == "bearish") & (A.touch_session == "asia") & (A.size_pts / A.atr > 0.35)
    return A


def size(A, n_nq, n_es, frac, cap, daily, max_m, mode):
    c = mp.COMM_RT
    r1 = A.stop_pts * A.pt + c
    n = pd.Series(np.where(A.market == "NQ", n_nq, n_es), index=A.index)
    n = n.where(n * r1 <= cap, 0)
    fit = np.minimum(np.floor(daily / r1), max_m).astype(int)
    if mode == "2x":
        n = n.where(~A.a_plus, np.minimum(2 * pd.Series(np.where(A.market == "NQ", n_nq, n_es), index=A.index), fit))
    elif mode == "full port":
        n = n.where(~A.a_plus, fit)
    k1 = np.floor(frac * n + 0.5).astype(int)
    leg1 = A.leg1_pts * A.pt - c - A.roll1 * (c + 0.5)
    leg2 = A.leg2_pts * A.pt - c - A.roll2 * (c + 0.5)
    T = A.assign(micros=n, k1=k1, risk_usd=n * r1, pnl_usd=(k1 * leg1 + (n - k1) * leg2).round(2))
    T["exit_time"] = pd.to_datetime(np.where(k1 == n, T.exit1_time, T.exit_time))
    T = T[n > 0].copy()
    T["R"] = T.pnl_usd / T.risk_usd
    return T.sort_values("exit_time").reset_index(drop=True)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    A = labels(k50.load())
    span = {"full": (pd.Timestamp("2026-12-04") - pd.Timestamp("2021-12-05")).days / 30.44,
            "pick": (k50.SPLIT - pd.Timestamp("2021-12-05")).days / 30.44,
            "check": (pd.Timestamp("2026-12-04") - k50.SPLIT).days / 30.44}
    rows = []
    for acct, (nq, es, frac, cap, ml, daily, goal, mm) in ACCTS.items():
        k50.MAX_LOSS, k50.DAILY, k50.GOAL = ml, daily, goal
        for mode in ("normal", "2x", "full port"):
            T = size(A, nq, es, frac, cap, daily, mm, mode)
            ap = T[T.a_plus]
            r = {"account": acct, "a_plus_size": mode, "a_plus_trades": len(ap),
                 "a_plus_avg_micros": round(ap.micros.mean(), 1), "a_plus_avg_risk_usd": round(ap.risk_usd.mean()),
                 "a_plus_worst_loss_usd": round(ap.pnl_usd.min()), "a_plus_usd_total": round(ap.pnl_usd.sum())}
            for p, g in (("full", T), ("pick", T[T.entry_time < k50.SPLIT]), ("check", T[T.entry_time >= k50.SPLIT])):
                s = k50.summary("", g, span[p])
                r.update({f"{p}_{k}": v for k, v in s.items() if k != "plan" and not k.startswith("usd_2")})
            rows.append(r)
            T.to_csv(OUT / f"trades_{acct.split(' ')[0]}_{acct.split(' ')[1]}_{mode.replace(' ', '_')}.csv", index=False)
    k50.MAX_LOSS, k50.DAILY, k50.GOAL = 2500.0, 1500.0, 1500.0
    G = pd.DataFrame(rows)
    cols = ["account", "a_plus_size", "a_plus_trades", "a_plus_avg_micros", "a_plus_avg_risk_usd", "a_plus_worst_loss_usd",
            "a_plus_usd_total", "full_green_pct", "full_usd_per_month", "full_worst_dip_usd", "full_worst_month_usd",
            "full_breaks", "full_pct_break_first", "full_median_days_to_buffer", "pick_usd_per_month", "pick_breaks",
            "check_usd_per_month", "check_breaks", "check_worst_dip_usd"]
    pt._write(OUT, "A++ trades sized up", __doc__, {"results": G[cols]})
    return G[cols]


if __name__ == "__main__":
    pd.set_option("display.width", 400)
    pd.set_option("display.max_columns", 30)
    print(run().to_string(index=False))
