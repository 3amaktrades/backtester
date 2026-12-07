"""Study 1.3: limit entry levels on the first tap of a clean daily FVG (NQ).

For every clean daily FVG that gets tapped, a limit order is tested at each level:
  touch (near edge), 5 / 10 / 20 / 30 / 40 pts inside, 25% / 50% (CE) / 75% / 100% of the gap.

Order life (first reaction only): the order is live from the first tap until the
first reaction has happened, i.e. until price has moved CANCEL points (25) away
from the gap's near edge in the gap's direction. If the entry price is not
reached before that, the trade is MISSED (it would only fill on a later retest,
which is not the first reaction). Point entries deeper than the gap itself
(e.g. 40 pts inside a 30-pt gap) are not valid for that gap and are skipped.

Fill rule: filled when price trades AT the entry price (low <= entry for longs,
high >= entry for shorts). If one 1-minute bar both reaches the entry and makes
the cancel move, we can't tell which came first: counted as MISSED (conservative)
and flagged.

After a fill, the same two views as the first-reaction study, measured from the
entry price:
  first leg  : until price comes back to the entry after moving 25 pts away, or the far edge breaks
  full move  : until a daily candle closes beyond the far edge (20-trading-day cap)
Run = best move in your favour. Drawdown = worst move against you.
No stops, targets, costs or slippage yet: those come in later sections.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies.daily_fvg_first_touch import (
    SESSION_ORDER, _md, build_daily, detect_daily_fvgs, first_touch, session_of,
)

CANCEL = 25.0
LEAVE = 25.0
CAP_DAYS = 20
THRESHOLDS = [10, 20, 30, 40, 50, 60, 75, 100, 125, 150, 200, 300]
LEVELS = [("touch", "pts", 0), ("5pts", "pts", 5), ("10pts", "pts", 10), ("20pts", "pts", 20),
          ("30pts", "pts", 30), ("40pts", "pts", 40), ("25pct", "pct", 0.25), ("50pct_CE", "pct", 0.50),
          ("75pct", "pct", 0.75), ("100pct", "pct", 1.0)]
LEVEL_ORDER = [x[0] for x in LEVELS]


def _leg(L, H, f, P, inv_bar, cap, leave):
    """Leg from fill bar f at price P (bullish frame). inv_bar = last bar of the day whose daily close
    invalidated the gap (or None). Returns run, drawdown, end reason, end bar offset, threshold hits."""
    stop = min(cap, inv_bar + 1) if inv_bar is not None else cap
    Ls, Hf = L[f:stop], H[f:stop].copy()
    Hf[0] = -np.inf
    retest_end = None
    if not np.isinf(leave):
        left_prev = np.r_[False, (np.maximum.accumulate(Hf) >= P + leave)[:-1]]
        retest = left_prev & (Ls <= P)
        retest_end = int(np.argmax(retest)) if retest.any() else None
    if retest_end is not None:
        end, reason = retest_end, "retest"
        fav = Hf[1:end]  # ending bar: only its adverse side counts
    else:
        end = len(Ls) - 1
        reason = "invalidated" if (inv_bar is not None and inv_bar < cap) else "cap"
        fav = Hf[1:end + 1]
    run = max(float(fav.max()) - P, 0.0) if len(fav) else 0.0
    dd = max(P - float(Ls[:end + 1].min()), 0.0)
    hits = {}
    for X in THRESHOLDS:
        h = fav >= P + X
        if h.any():
            j = 1 + int(np.argmax(h))
            hits[X] = (j, max(P - float(Ls[:j + 1].min()), 0.0))
    return run, dd, reason, end, hits


def entries(adj: pd.DataFrame, daily: pd.DataFrame, touches: pd.DataFrame) -> pd.DataFrame:
    h, l = adj["high"].to_numpy(), adj["low"].to_numpy()
    t_ns = adj.index.asi8
    ny = adj.index.tz_convert("America/New_York")
    mod = np.asarray(ny.hour * 60 + ny.minute)
    day_first_i, day_last_i = daily["first_i"].to_numpy(), daily["last_i"].to_numpy()
    rows = []
    for r in touches[touches.touched].itertuples(index=False):
        t0 = int(adj.index.searchsorted(pd.Timestamp(r.touch_time_utc)))
        bull = r.direction == "bullish"
        if bull:
            L, H, P0, near, far = l, h, r.touch_price, r.top, r.bottom
        else:
            L, H, P0, near, far = -h, -l, -r.touch_price, -r.bottom, -r.top
        size = r.size_pts
        td_k = int(np.searchsorted(day_first_i, t0, side="right") - 1)
        cap = day_last_i[min(td_k + CAP_DAYS - 1, len(day_last_i) - 1)] + 1
        # bar where the first reaction is complete: CANCEL pts beyond the near edge (from bar after tap)
        dclose = daily["close"].to_numpy()[td_k:] * (1 if bull else -1)
        inv = dclose < far
        inv_bar = day_last_i[td_k + int(np.argmax(inv))] if inv.any() else None
        away = H[t0 + 1:cap] >= near + CANCEL
        cancel_bar = t0 + 1 + int(np.argmax(away)) if away.any() else cap
        for name, kind, v in LEVELS:
            depth = v if kind == "pts" else v * size
            base = {"fvg_id": r.fvg_id, "direction": r.direction, "touch_session": r.touch_session,
                    "touch_date": r.touch_trading_date, "size_pts": size, "level": name, "depth_pts": depth}
            if name == "touch":
                E, f, amb = P0, t0, False
            else:
                if kind == "pts" and depth > size + 1e-9:
                    rows.append({**base, "status": "gap_too_small"})
                    continue
                E = near - depth
                if P0 <= E:  # tap bar opened at or below this level already
                    f, amb = t0, False
                else:
                    reach = L[t0:cancel_bar + 1] <= E
                    if not reach.any():
                        rows.append({**base, "status": "missed"})
                        continue
                    f = t0 + int(np.argmax(reach))
                    amb = f == cancel_bar
                    if amb:
                        rows.append({**base, "status": "missed", "ambiguous_bar": True})
                        continue
                E = min(E, P0) if P0 <= E else E
            rec = {**base, "status": "filled", "ambiguous_bar": amb,
                   "entry_price": E if bull else -E,
                   "entry_price_native": (E if bull else -E) - (r.top - r.native_top),
                   "fill_time_ny": ny[f].tz_localize(None), "fill_session": session_of(int(mod[f])),
                   "minutes_tap_to_fill": (t_ns[f] - t_ns[t0]) / 60e9}
            for tag, lv in (("leg", LEAVE), ("full", np.inf)):
                run, dd, reason, end, hits = _leg(L, H, f, E, inv_bar, cap, lv)
                rec.update({f"{tag}_run_pts": run, f"{tag}_drawdown_pts": dd, f"{tag}_end": reason,
                            f"{tag}_minutes": (t_ns[f + end] - t_ns[f]) / 60e9})
                for X in THRESHOLDS:
                    rec[f"{tag}_hit_{X}"] = X in hits
                    if X in hits:
                        rec[f"{tag}_min_to_{X}"] = (t_ns[f + hits[X][0]] - t_ns[f]) / 60e9
                        rec[f"{tag}_dd_before_{X}"] = hits[X][1]
            rows.append(rec)
    return pd.DataFrame(rows)


def _q(x, p=0.5):
    x = pd.Series(x).dropna()
    return round(float(x.quantile(p)), 1) if len(x) else np.nan


def summarize(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    touch_full = df[(df.level == "touch")].set_index("fvg_id")["full_run_pts"]

    def block(g):
        valid = g[g.status != "gap_too_small"]
        fill = valid[valid.status == "filled"]
        miss = valid[valid.status == "missed"]
        mrun = touch_full.reindex(miss.fvg_id)
        d = {"setups": len(g), "valid_setups": len(valid), "gap_too_small": int((g.status == "gap_too_small").sum()),
             "filled": len(fill), "fill_rate_pct": round(100 * len(fill) / len(valid), 1) if len(valid) else np.nan,
             "missed": len(miss),
             "missed_that_ran_50_from_touch": int((mrun >= 50).sum()),
             "missed_that_ran_100_from_touch": int((mrun >= 100).sum())}
        for tag in ("leg", "full"):
            d[f"{tag}_run_median"] = _q(fill[f"{tag}_run_pts"])
            d[f"{tag}_run_avg"] = round(fill[f"{tag}_run_pts"].mean(), 1) if len(fill) else np.nan
            d[f"{tag}_drawdown_median"] = _q(fill[f"{tag}_drawdown_pts"])
            d[f"{tag}_drawdown_avg"] = round(fill[f"{tag}_drawdown_pts"].mean(), 1) if len(fill) else np.nan
            d[f"{tag}_drawdown_p90"] = _q(fill[f"{tag}_drawdown_pts"], .9)
        return d

    def groups(x):
        for dname in ("all", "bullish", "bearish"):
            g = x if dname == "all" else x[x.direction == dname]
            yield dname, "all", g
            for s in SESSION_ORDER:
                gs = g[g.touch_session == s]
                if len(gs):
                    yield dname, s, gs

    out = {}
    rows = []
    for lvl in LEVEL_ORDER:
        for dname, s, g in groups(df[df.level == lvl]):
            rows.append({"entry": lvl, "direction": dname, "session": s, **block(g)})
    out["entries"] = pd.DataFrame(rows)

    for tag, label in (("leg", "first_leg"), ("full", "full_move")):
        rows = []
        for lvl in LEVEL_ORDER:
            for dname, s, g in groups(df[df.level == lvl]):
                fill = g[g.status == "filled"]
                valid = g[g.status != "gap_too_small"]
                row = {"entry": lvl, "direction": dname, "session": s, "filled": len(fill)}
                for X in THRESHOLDS:
                    hit = fill[f"{tag}_hit_{X}"].sum() if len(fill) else 0
                    row[f"p{X}_of_fills"] = round(100 * hit / len(fill), 1) if len(fill) else np.nan
                for X in (50, 100, 200):
                    hit = fill[f"{tag}_hit_{X}"].sum() if len(fill) else 0
                    row[f"p{X}_of_all_setups"] = round(100 * hit / len(valid), 1) if len(valid) else np.nan
                rows.append(row)
        out[f"targets_{label}"] = pd.DataFrame(rows)

        rows = []
        for lvl in LEVEL_ORDER:
            fill = df[(df.level == lvl) & (df.status == "filled")]
            for X in THRESHOLDS:
                hit = fill[fill[f"{tag}_hit_{X}"] == True]  # noqa: E712
                rows.append({"entry": lvl, "threshold": X, "filled": len(fill),
                             "reached_pct": round(100 * len(hit) / len(fill), 1) if len(fill) else np.nan,
                             "median_minutes": _q(hit.get(f"{tag}_min_to_{X}", pd.Series(dtype=float))),
                             "median_drawdown_before": _q(hit.get(f"{tag}_dd_before_{X}", pd.Series(dtype=float))),
                             "p90_drawdown_before": _q(hit.get(f"{tag}_dd_before_{X}", pd.Series(dtype=float)), .9)})
        out[f"time_and_drawdown_{label}"] = pd.DataFrame(rows)
    return out


DEFINITIONS = f"""## Definitions (simple)

- Setup: the first tap into a clean daily FVG (never touched before), NQ 1-minute data.
- Entry levels: touch = the edge of the gap. "N pts" = N points inside the gap from the edge.
  "25pct / 50pct_CE / 75pct / 100pct" = that far through the gap (100% = the far edge).
- Your order waits from the first tap until price has bounced {CANCEL:.0f} pts away from the gap edge.
  If price never reaches your entry before that bounce, the trade is MISSED.
- Filled = price traded at your entry price. If the same 1-minute bar did both (filled and bounced),
  it is counted as missed to stay on the safe side.
- Gap too small = a points entry deeper than the whole gap (example: 40 pts inside a 30-pt gap). Skipped.
- Run = best move in your favour after entry. Drawdown = worst move against you after entry.
- Gap fails (invalidated) = a daily candle CLOSES beyond the far edge. A wick through it does not count,
  so deep entries (75%, 100%) are not cut off the moment price pokes past the far edge.
- First leg = until price comes back to your entry after moving {LEAVE:.0f} pts away, or the gap fails.
- Full move = until the gap fails, up to 20 trading days.
- pX_of_fills = % of filled trades that ran X pts. pX_of_all_setups = same, out of ALL setups
  (misses count as no trade), so you can compare entries fairly.
- Missed that ran 50/100 = missed trades where price still ran 50/100 pts from the gap edge:
  the good trades you gave up by waiting deeper.
- No stops, targets, commissions or slippage yet.

"""


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir="results/nq_daily_fvg/1.3_entries") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    touches = first_touch(raw, adj, offset, daily, detect_daily_fvgs(daily))
    touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
    df = entries(adj, daily, touches)
    df.to_csv(out_dir / "trades_per_entry_level.csv", index=False)
    df.to_parquet(out_dir / "trades_per_entry_level.parquet", index=False)
    tables = summarize(df)
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("# NQ daily FVG, study 1.3: entry levels on the first tap\n\n")
        f.write(f"{int(touches.touched.sum())} clean first taps, {raw.index[0].date()} to {raw.index[-1].date()}.\n\n")
        f.write(DEFINITIONS)
        f.write("Session rows are in the CSV files; this page shows all / bullish / bearish.\n\n")
        for name, t in tables.items():
            t.to_csv(out_dir / f"summary_{name}.csv", index=False)
            show = t[t.session == "all"] if "session" in t.columns else t
            f.write(f"## {name}\n\n{_md(show)}\n\n")
    return {"trades": df, "tables": tables}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 300)
    pd.set_option("display.max_columns", 60)
    for k, v in res["tables"].items():
        print(f"\n== {k} ==")
        show = v[(v.session == "all") & (v.direction == "all")] if "session" in v.columns else v
        print(show.to_string(index=False))
