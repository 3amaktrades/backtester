"""Daily bias filter for the NY AM first 1m IFVG test (ny_am_first_ifvg).

Only take the NY AM IFVG trade if it points the same way as the daily bias. Bias is decided at 9:30 ET from what
price did overnight (18:00 -> 9:29) at daily fair value gaps (daily candle 18:00-17:00, back-adjusted):

- "plan":      a CLEAN daily gap (never touched before) got its FIRST tap overnight, a 1m IFVG in the gap's direction
               then printed before 9:30 (the daily plan's own trigger: an opposite 1m gap formed up to 4 hours before
               the tap, closed through after the tap), and price had not traded through the gap's far side before
               that. Bullish gap -> long bias, bearish gap -> short bias.
- "first_tap": a clean daily gap got its first tap overnight and the 9:29 close is not beyond the gap's far side
               (no IFVG needed).
- "any_tap":   ANY still-valid daily gap (no daily close beyond its far side yet) was tapped overnight and the 9:29
               close is not beyond its far side.
If the same night gives both a long and a short bias, there is no bias that day. Days with no bias = no trade.

Run after ny_am_first_ifvg:  python -m backtester.studies.ny_am_ifvg_bias  -> results/ny_am_first_ifvg/daily_bias/
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import to_ny, trading_day
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs
from backtester.studies.ny_am_first_ifvg import MARKETS, OPEN, summarize, by_year

SRC = Path("results/ny_am_first_ifvg")


def bias_for_market(path):
    raw = load_bars(path)
    adj, _ = back_adjust(raw)
    o, h, l, c = (adj[x].to_numpy() for x in ("open", "high", "low", "close"))
    mins = np.asarray(to_ny(adj.index).hour * 60 + to_ny(adj.index).minute)
    daily = build_daily(adj)
    F = detect_daily_fvgs(daily)
    fi, li = daily.first_i.to_numpy(), daily.last_i.to_numpy()
    dcl = daily.close.to_numpy()
    nd = len(daily)
    # per day: index of last bar before 9:30 (overnight end)
    on_end = np.full(nd, -1)
    for d in range(nd):
        m = mins[fi[d]:li[d] + 1]
        k = np.flatnonzero((m >= OPEN) & (m < 16 * 60))
        on_end[d] = fi[d] + k[0] - 1 if k.size else -1
    on_hi = np.array([h[fi[d]:on_end[d] + 1].max() if on_end[d] >= fi[d] else np.nan for d in range(nd)])
    on_lo = np.array([l[fi[d]:on_end[d] + 1].min() if on_end[d] >= fi[d] else np.nan for d in range(nd)])
    c929 = np.array([c[on_end[d]] if on_end[d] >= fi[d] else np.nan for d in range(nd)])
    votes = {b: [set() for _ in range(nd)] for b in ("plan", "first_tap", "any_tap")}
    for g in F.itertuples(index=False):
        bull = g.direction == "bullish"
        d0 = g.k_idx + 1
        if d0 >= nd:
            continue
        sign = 1 if bull else -1
        # invalidation: first daily close beyond far side
        beyond = (dcl[d0:] < g.bottom) if bull else (dcl[d0:] > g.top)
        inv = d0 + int(np.argmax(beyond)) if beyond.any() else nd
        # any_tap: alive at start of day d (d <= inv), touched overnight, 9:29 close not beyond far side
        for d in range(d0, min(inv, nd - 1) + 1):
            if on_end[d] < fi[d]:
                continue
            touched = on_lo[d] <= g.top if bull else on_hi[d] >= g.bottom
            ok = c929[d] >= g.bottom if bull else c929[d] <= g.top
            if touched and ok:
                votes["any_tap"][d].add(sign)
        # first tap (clean gap)
        a = fi[d0]
        zone = (l[a:] <= g.top) if bull else (h[a:] >= g.bottom)
        if not zone.any():
            continue
        t = a + int(np.argmax(zone))
        d = int(np.searchsorted(li, t))
        if d > inv or d >= nd or on_end[d] < fi[d] or t > on_end[d]:
            continue  # first tap was not overnight (or gap already dead)
        ok = c929[d] >= g.bottom if bull else c929[d] <= g.top
        if not ok:
            continue
        votes["first_tap"][d].add(sign)
        # plan trigger: opposite 1m gap formed within 4h before the tap, closed through after the tap, before 9:30,
        # and before price trades through the gap's far side
        e = on_end[d]
        far_hit = np.flatnonzero((l[t:e + 1] < g.bottom) if bull else (h[t:e + 1] > g.top))
        stop_at = t + far_hit[0] if far_hit.size else e + 1
        lo = max(2, t - 240)
        fired = False
        for k in range(lo, e + 1):
            if bull and h[k] < l[k - 2]:        # bearish 1m gap, inverted by a close above its top
                top1 = l[k - 2]
                hit = np.flatnonzero(c[max(k + 1, t):min(e, stop_at - 1) + 1] > top1)
            elif not bull and l[k] > h[k - 2]:  # bullish 1m gap, inverted by a close below its bottom
                bot1 = h[k - 2]
                hit = np.flatnonzero(c[max(k + 1, t):min(e, stop_at - 1) + 1] < bot1)
            else:
                continue
            if hit.size:
                fired = True
                break
        if fired:
            votes["plan"][d].add(sign)
    rows = []
    for b, v in votes.items():
        for d in range(nd):
            if len(v[d]) == 1:
                rows.append({"bias_rule": b, "day": daily.index[d], "bias": "long" if 1 in v[d] else "short"})
            elif len(v[d]) == 2:
                rows.append({"bias_rule": b, "day": daily.index[d], "bias": "conflict"})
    return pd.DataFrame(rows)


def run(out_dir=SRC / "daily_bias"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    T = pd.read_csv(SRC / "all_trades.csv", parse_dates=["day"])
    T = T[~T.skipped]
    span = (T.day.max() - T.day.min()).days / 30.44
    B = pd.concat([bias_for_market(p).assign(market=m) for m, (p, *_) in MARKETS.items()], ignore_index=True)
    B.to_csv(out / "bias_days.csv", index=False)
    parts, tables = [], []
    base = summarize(T.assign(skipped=False), span).assign(bias_rule="none (all trades)", side="all")
    tables.append(base)
    for b in ("plan", "first_tap", "any_tap"):
        x = T.merge(B[B.bias_rule == b][["market", "day", "bias"]], on=["market", "day"], how="left")
        w = x[x.bias == x.direction].assign(skipped=False)
        a = x[x.bias.isin(["long", "short"]) & (x.bias != x.direction)].assign(skipped=False)
        w.assign(bias_rule=b).to_csv(out / f"trades_with_bias_{b}.csv", index=False)
        tables.append(summarize(w, span).assign(bias_rule=b, side="WITH bias"))
        tables.append(summarize(a, span).assign(bias_rule=b, side="against bias"))
        parts.append(by_year(w).assign(bias_rule=b))
    S = pd.concat(tables, ignore_index=True)
    cols = ["bias_rule", "side"] + [c for c in S.columns if c not in ("bias_rule", "side")]
    S = S[cols]
    S.to_csv(out / "summary.csv", index=False)
    Y = pd.concat(parts, ignore_index=True)
    Y.to_csv(out / "by_year_with_bias.csv", index=False)
    cnt = B.groupby(["market", "bias_rule", "bias"]).size().unstack(fill_value=0).reset_index()
    cnt.to_csv(out / "bias_day_counts.csv", index=False)
    with open(out / "summary.md", "w", encoding="utf-8") as fh:
        fh.write("# NY AM first IFVG + daily bias filter\n\n```\n" + __doc__ + "```\n\n## Bias days\n\n" + _md(cnt)
                 + "\n\n## Summary\n\n" + _md(S) + "\n\n## By year (with bias)\n\n" + _md(Y) + "\n")
    return {"S": S, "Y": Y, "cnt": cnt}


if __name__ == "__main__":
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    r = run()
    print(r["cnt"].to_string(index=False))
    print(r["S"].drop(columns=["median_target_pts"]).to_string(index=False))
