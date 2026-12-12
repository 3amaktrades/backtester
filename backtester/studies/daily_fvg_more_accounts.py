"""The current daily gap plan (flat by 4 PM, NQ + ES, followers) sized for the 100k, 300k and 450k accounts.

Accounts (user, 2026-12-11; daily loss limit = payout buffer):
    100k  daily $3,000   max loss $5,000        300k  daily $9,000   max loss $15,000
    450k  daily $13,500  max loss $22,500 (confirmed by the user 2026-12-11)
    50k ($1,500 / $2,500) and 150k ($4,500 / $7,500) are re-measured the same way for comparison.
The max loss trails the END OF DAY balance (confirmed by the user); assumed that it never locks. Contract limit for A++ full port: 10 micros per
$10k of account (extends the 50 / 150 used before; to confirm with the firm).

Stricter account check than the earlier tables: NQ and ES trades that are open TOGETHER are added up minute by minute
(worst price of each minute). Before, trades were checked one after another, so shared open losses were missed.
  - day's combined loss touches the daily limit -> everything is flattened there (the day ends at exactly -limit);
  - balance + the day's worst point touches (highest end-of-day balance - max loss) -> account broken, new one starts.
Sizing grid, in units of a 50k account: MNQ 1-6, MES 0-6 (half steps on the bigger accounts), sold at 0.5R none / 1/4 /
1/2 / 3/4 / all, max risk per trade $500-$1,500.
  best  = most $/month in Dec 2021-2024 with no break and 70%+ green trades
  safer = same, but the 2021-24 worst dip must stay under 60% of the max loss
  middle = 3.5 MNQ + 2 MES per 50k, half at 0.5R, max $1,250 per 50k. NOT a blind pick: chosen after seeing all 5 years
Best and safer are then checked on 2025-26. Fresh accounts: start a new one on the first trade of each month and see whether it
reaches the buffer or breaks first.

Run:  python -m backtester.studies.daily_fvg_more_accounts  -> .../flat_by_4pm/more_accounts/
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import to_ny
from backtester.studies import daily_fvg_50k_flat_4pm as k50
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies.daily_fvg_a_plus_size import labels
from backtester.studies.daily_fvg_first_touch import _md
from backtester.studies.daily_fvg_gold import _streak
from backtester.studies.daily_fvg_pullback_entry import CUT, P1_M, P2_M, SPAN_M, ifvg_info

OUT = Path("results/es_ym_daily_fvg/nq_and_es/either_index/flat_by_4pm/more_accounts")
PATHS = {"NQ": "data/raw/NQ.v.0_ohlcv-1m", "ES": "data/raw/ES.v.0_ohlcv-1m"}
# name: (max loss, daily limit = buffer, size of the account in 50k units)
ACCTS = {"50k": (2500, 1500, 1), "100k": (5000, 3000, 2), "150k": (7500, 4500, 3), "300k": (15000, 9000, 6),
         "450k": (22500, 13500, 9)}
FRACS = {0: "none", 0.25: "1/4", 0.5: "1/2", 0.75: "3/4", 1: "all"}
CAPS = (500, 750, 1000, 1250, 1500)
C = mp.COMM_RT
SLIP = 0.25


class Book:
    """All plan trades (no risk cap) with their minute-by-minute worst value per micro, from entry to 4 PM."""

    def __init__(self, A=None):
        """A: other trades in the same layout (times floored to the minute; optional first_low = lowest price from the
        entry to the end of that minute, long frame). None = the plan's trades."""
        if A is None:
            A = labels(k50.load())
            A = A.merge(ifvg_info()[["market", "kind", "fvg_id", "entry", "sgn"]], on=["market", "kind", "fvg_id"],
                        how="left", validate="one_to_one")
        A = A.sort_values("entry_time", kind="stable").reset_index(drop=True)
        self.A = A
        self.day = (A.entry_time + pd.Timedelta(hours=6)).dt.normalize()
        self.net1 = (A.leg1_pts * A.pt - C - A.roll1 * (C + 0.5)).to_numpy()
        self.net2 = (A.leg2_pts * A.pt - C - A.roll2 * (C + 0.5)).to_numpy()
        self.r1 = (A.stop_pts * A.pt + C).to_numpy()
        self.nq = (A.market == "NQ").to_numpy()
        ti, mn, v1, v2 = [], [], [], []
        for m, path in PATHS.items():
            adj, _ = back_adjust(load_bars(path))
            ny = to_ny(adj.index).tz_localize(None)
            lo, hi = adj.low.to_numpy(), adj.high.to_numpy()
            for r in A[A.market == m].itertuples():
                i = r.Index
                f = int(ny.searchsorted(r.entry_time))
                e = int(ny.searchsorted(self.day[i] + pd.Timedelta(hours=16)))
                j1, j2 = int(ny.searchsorted(r.exit1_time)) - f, int(ny.searchsorted(r.exit_time)) - f
                # every minute of the clock, so NQ and ES line up even if one has no print
                clock = ((ny[f:e] - self.day[i]) / pd.Timedelta(minutes=1)).to_numpy().astype(int)
                low = ((lo[f:e] if r.sgn == 1 else -hi[f:e]) - r.entry)
                if "first_low" in A:
                    low[0] = r.first_low - r.entry
                mark = np.maximum(low, -(r.stop_pts + SLIP))
                k = np.arange(e - f)
                a = np.where(k < j1, mark * r.pt - C, self.net1[i])
                a[j1] = min(mark[j1] * r.pt - C, self.net1[i])
                be = np.where(k > j1, np.maximum(low, -SLIP), mark)        # after 0.5R the stop sits at the entry
                b = np.where(k < j2, be * r.pt - C, self.net2[i])
                b[j2] = min(be[j2] * r.pt - C, self.net2[i])
                full = np.arange(clock[0], 16 * 60)
                at = np.searchsorted(clock, full, side="right") - 1
                ti.append(np.full(len(full), i))
                mn.append(full)
                v1.append(a[at])
                v2.append(b[at])
        self.ti, mn = np.concatenate(ti), np.concatenate(mn)
        self.v1, self.v2 = np.concatenate(v1), np.concatenate(v2)
        self.days, dcode = np.unique(self.day.to_numpy(), return_inverse=True)
        self.dcode = dcode
        key = dcode[self.ti] * 10000 + (mn + 1000)
        uk, self.slot = np.unique(key, return_inverse=True)
        self.slot_day = uk // 10000
        self.first_slot = np.flatnonzero(np.r_[True, np.diff(self.slot_day) > 0])

    def size(self, n_nq, n_es, frac, cap, a_plus=None, daily=None, max_m=None):
        n = np.where(self.nq, n_nq, n_es)
        ok = n * self.r1 <= cap
        n = np.where(ok, n, 0)
        if a_plus:
            ap = self.A.a_plus.to_numpy()
            fit = np.minimum(np.floor(daily / self.r1), max_m).astype(int)
            n = np.where(ap, np.minimum(2 * np.where(self.nq, n_nq, n_es), fit) if a_plus == "2x" else fit, n)
        return n, np.floor(frac * n + 0.5).astype(int)

    def day_table(self, n, k1):
        """(closed P&L, worst combined point) of every trading day, before the daily limit."""
        val = k1[self.ti] * self.v1 + (n - k1)[self.ti] * self.v2
        path = np.bincount(self.slot, weights=val)
        worst = np.minimum(np.minimum.reduceat(path, self.first_slot), 0)
        close = np.bincount(self.dcode, weights=k1 * self.net1 + (n - k1) * self.net2, minlength=len(self.days))
        return close, worst


def account(close, worst, max_loss, daily):
    bal = peak = top = 0.0
    net = dip = 0.0
    breaks = hits = 0
    for c, w in zip(close, worst):
        if w <= -daily:
            c = w = -daily
            hits += 1
        dip = max(dip, top - (bal + w))
        if bal + w <= peak - max_loss:
            net += peak - max_loss - bal
            bal = peak = top = 0.0
            breaks += 1
            continue
        bal += c
        net += c
        peak = max(peak, bal)
        top = peak
    return net, dip, breaks, hits


def fresh(days, active, close, worst, max_loss, daily):
    """Start on the first trade of each month: buffer (= daily limit amount) or break first?"""
    d = pd.DatetimeIndex(days)
    idx = np.flatnonzero(active)
    starts = pd.Series(idx, index=d[idx].to_period("M")).groupby(level=0).first()
    res, t = [], []
    for s in starts:
        bal = peak = 0.0
        out = "neither"
        for q in range(s, len(d)):
            c, w = (close[q], worst[q]) if worst[q] > -daily else (-daily, -daily)
            if bal + w <= peak - max_loss:
                out = "broke"
                break
            bal += c
            peak = max(peak, bal)
            if bal >= daily:
                out = "buffer"
                t.append((d[q] - d[s]).days)
                break
        res.append(out)
    r = pd.Series(res)
    return {"fresh_starts": len(r), "reach_buffer_first_pct": round(100 * (r == "buffer").mean()),
            "break_first_pct": round(100 * (r == "broke").mean()), "median_days_to_buffer": int(np.median(t)) if t else None}


def report(B, n, k1, ml, dl, full=True):
    pnl = k1 * B.net1 + (n - k1) * B.net2
    on = n > 0
    close, worst = B.day_table(n, k1)
    d1 = B.days < np.datetime64(CUT)
    e1 = (B.A.entry_time < CUT).to_numpy()
    r = {}
    for p, dm, tm, mo in (("full", np.ones(len(B.days), bool), np.ones(len(n), bool), SPAN_M), ("pick", d1, e1, P1_M),
                          ("check", ~d1, ~e1, P2_M)):
        net, dip, br, hit = account(close[dm], worst[dm], ml, dl)
        x = pnl[on & tm]
        r.update({f"{p}_trades": len(x), f"{p}_green_pct": round(100 * (x > 0).mean(), 1),
                  f"{p}_usd_per_month": round(net / mo), f"{p}_worst_dip_usd": round(dip), f"{p}_breaks": br,
                  f"{p}_daily_limit_days": hit})
    if full:
        m = pd.Series(close, index=pd.DatetimeIndex(B.days)).clip(lower=-dl).groupby(lambda t: t.to_period("M")).sum()
        order = np.argsort(B.A.exit_time.to_numpy()[on], kind="stable")
        act = np.bincount(B.dcode, weights=on, minlength=len(B.days)) > 0
        r.update({"worst_month_usd": round(m.min()), "losing_streak": _streak(pd.Series(pnl[on][order])),
                  "biggest_risk_usd": round((n * B.r1).max()), "dip_pct_of_max_loss": round(100 * r["full_worst_dip_usd"] / ml),
                  **fresh(B.days, act, close, worst, ml, dl)})
    return r


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    B = Book()
    print(len(B.A), "trades before any risk cap,", int(B.A.a_plus.sum()), "A++")
    # sanity: the current plans
    heads, grids = [], []
    inv = {v: k for k, v in FRACS.items()}
    for acct, (ml, dl, u) in ACCTS.items():
        steps = [x * u for x in (np.arange(1, 7) if u == 1 else np.arange(1, 6.01, 0.5))]
        rows, seen = [], set()
        for a in steps:
            for b in [0, *steps]:
                a_, b_ = int(round(a)), int(round(b))
                for fr in FRACS:
                    for cap in CAPS:
                        n, k1 = B.size(a_, b_, fr, cap * u)
                        key = (a_, b_, int(np.floor(fr * a_ + .5)), int(np.floor(fr * b_ + .5)), cap)
                        if key in seen:
                            continue
                        seen.add(key)
                        rows.append({"account": acct, "mnq": a_, "mes": b_, "sold_at_half_R": FRACS[fr], "max_risk_usd": cap * u,
                                     **report(B, n, k1, ml, dl, full=False)})
        G = pd.DataFrame(rows)
        grids.append(G)
        ok = G[(G.pick_breaks == 0) & (G.pick_green_pct >= 70)].sort_values("pick_usd_per_month", ascending=False)
        best, safe = ok.iloc[0], ok[ok.pick_worst_dip_usd <= 0.6 * ml].iloc[0]
        plans = [("best (picked on 2021-24)", (best.mnq, best.mes, inv[best.sold_at_half_R], best.max_risk_usd)),
                 ("safer (picked on 2021-24)", (safe.mnq, safe.mes, inv[safe.sold_at_half_R], safe.max_risk_usd)),
                 ("middle (chosen after seeing all 5 years)", (int(3.5 * u), 2 * u, 0.5, 1250 * u)),
                 ("50k best plan scaled", (4 * u, 3 * u, 0.5, 1500 * u)),
                 ("50k safer plan scaled", (3 * u, 2 * u, 0.25, 1000 * u))]
        if acct == "150k":
            plans.append(("current 150k plan", (4, 4, 0.25, 3500)))
        for lab, (a, b, fr, cap) in plans:
            for ap in (None, "2x", "full port"):
                n, k1 = B.size(int(a), int(b), fr, cap, ap, dl, 50 * u)
                heads.append({"account": acct, "plan": lab, "mnq": int(a), "mes": int(b), "sold_at_half_R": FRACS[fr],
                              "max_risk_usd": int(cap), "a_plus_size": ap or "normal", **report(B, n, k1, ml, dl)})
                if ap is None:
                    pnl = k1 * B.net1 + (n - k1) * B.net2
                    B.A.assign(micros=n, sold_at_half_R=k1, risk_usd=n * B.r1, pnl_usd=pnl)[n > 0].to_csv(
                        OUT / f"trades_{acct}_{lab.split(' (')[0].replace(' ', '_')}.csv", index=False)
        print(acct, "done", len(G), "sizings", flush=True)
    H, G = pd.DataFrame(heads), pd.concat(grids)
    H.to_csv(OUT / "plans.csv", index=False)
    G.to_csv(OUT / "grid_all.csv", index=False)
    with open(OUT / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# The plan on 100k, 300k and 450k accounts\n\n```\n" + __doc__ + "```\n\n" + _md(H) + "\n")
    return H, G


if __name__ == "__main__":
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 60)
    pd.set_option("display.max_rows", 200)
    H, G = run()
    c = ["account", "plan", "mnq", "mes", "sold_at_half_R", "max_risk_usd", "a_plus_size", "full_trades", "full_green_pct",
         "full_usd_per_month", "full_worst_dip_usd", "dip_pct_of_max_loss", "full_breaks", "full_daily_limit_days",
         "pick_usd_per_month", "check_usd_per_month", "pick_breaks", "check_breaks", "worst_month_usd", "break_first_pct",
         "median_days_to_buffer"]
    print(H[c].to_string(index=False))
