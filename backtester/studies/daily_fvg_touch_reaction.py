"""Study 1.1 (user's definition): first touch = tap into a daily FVG + a reaction out of it.

A touch episode starts at the first 1-minute bar that trades into the gap (after
candle 3 has closed) and ends at the first of:
  - REACTION: price moves back in the gap's direction by at least R from the
    deepest point reached since the tap (bullish gap: R up from the lowest low;
    bearish gap: R down from the highest high). There is no day or session limit.
  - INVALIDATED: a daily candle (18:00-17:00 New York) closes beyond the far edge
    before any reaction.
  - end of data (censored).
Penetration = deepest point reached during the episode, measured from the near
edge, in points and as % of the gap size.

Within one 1-minute bar we can't see whether the high or the low came first. A
reaction is only checked against the deepest point of EARLIER bars, and when the
reaction bar also makes a new extreme we count that deeper extreme in the
penetration (the conservative choice) and flag the bar as ambiguous.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies.daily_fvg_first_touch import (
    SESSION_ORDER, _md, _pct, build_daily, detect_daily_fvgs, first_touch,
)

# Reaction sizes tested. ("pts", 50) is the headline default.
THRESHOLDS = [("pts", 20), ("pts", 50), ("pts", 100), ("gap", 0.5), ("gap", 1.0)]
DEFAULT = ("pts", 50)
CHUNK = 50_000


def _label(kind: str, v: float) -> str:
    return f"{int(v)}pts" if kind == "pts" else f"{int(v * 100)}pct_of_gap"


def _scan_reaction(L: np.ndarray, H: np.ndarray, ti: int, limit: int, R: float):
    """Bullish orientation. Returns (reaction_bar or None, deepest low up to the end of the episode)."""
    curmin = L[ti]
    j = ti + 1
    while j <= limit:
        e = min(j + CHUNK, limit + 1)
        lows = L[j:e]
        prior = np.minimum.accumulate(np.r_[curmin, lows])[:-1]  # deepest of earlier bars
        hit = H[j:e] >= prior + R
        if hit.any():
            r = j + int(np.argmax(hit))
            return r, min(prior[r - j], L[r]), bool(L[r] < prior[r - j])
        curmin = min(curmin, lows.min())
        j = e
    return None, curmin, False


def reaction_episodes(adj: pd.DataFrame, daily: pd.DataFrame, touches: pd.DataFrame) -> pd.DataFrame:
    h, l = adj["high"].to_numpy(), adj["low"].to_numpy()
    idx = adj.index
    n = len(adj)
    day_first_i = daily["first_i"].to_numpy()
    day_last_i = daily["last_i"].to_numpy()
    day_close = daily["close"].to_numpy()
    rows = []
    for r in touches.itertuples(index=False):
        base = {"fvg_id": r.fvg_id}
        if not r.touched:
            continue
        ti = int(idx.searchsorted(pd.Timestamp(r.touch_time_utc)))
        td_k = int(np.searchsorted(day_first_i, ti, side="right") - 1)
        bull = r.direction == "bullish"
        size = r.size_pts
        if bull:
            L, H, near, far = l, h, r.top, r.bottom
            beyond = day_close[td_k:] < far
        else:  # mirror: a bearish gap is a bullish gap on negated prices
            L, H, near, far = -h, -l, -r.bottom, -r.top
            beyond = day_close[td_k:] > r.top
        inv_k = td_k + int(np.argmax(beyond)) if beyond.any() else None
        limit = day_last_i[inv_k] if inv_k is not None else n - 1
        for kind, v in THRESHOLDS:
            R = v if kind == "pts" else v * size
            rb, deepest, amb = _scan_reaction(L, H, ti, limit, R)
            pen_pts = near - deepest
            rec = {**base, "threshold": _label(kind, v), "reaction_pts": R}
            if rb is not None:
                outcome = "reacted"
                end_bar = rb
            elif inv_k is not None:
                outcome = "invalidated"
                end_bar = limit
            else:
                outcome = "no_reaction_yet"
                end_bar = n - 1
            rec.update({
                "outcome": outcome,
                "episode_end_utc": idx[end_bar],
                "hours_tap_to_end": (idx[end_bar] - idx[ti]).total_seconds() / 3600,
                "max_penetration_pts": pen_pts,
                "max_penetration_pct": pen_pts / size * 100 if size > 0 else np.nan,
                "beyond_far_edge": bool(pen_pts > size + 1e-9),
                "reaction_bar_ambiguous": amb,
            })
            rows.append(rec)
    return pd.DataFrame(rows)


def summarize(ep: pd.DataFrame, touches: pd.DataFrame) -> dict[str, pd.DataFrame]:
    m = ep.merge(touches[["fvg_id", "direction", "size_pts", "touch_session", "trading_days_to_touch",
                          "calendar_days_to_touch", "hours_to_touch"]], on="fvg_id")
    m["pen_in_pts"] = np.minimum(m.max_penetration_pts, m.size_pts)
    m["pen_in_pct"] = m.max_penetration_pct.clip(upper=100)

    def block(g):
        d = {"touched": len(g),
             "reacted_pct": _pct(g.outcome.eq("reacted")),
             "invalidated_pct": _pct(g.outcome.eq("invalidated")),
             "no_reaction_yet_pct": _pct(g.outcome.eq("no_reaction_yet"))}
        for name, x in (("pts", g.pen_in_pts), ("pct", g.pen_in_pct)):
            d.update({f"avg_pen_{name}": round(x.mean(), 1), f"median_pen_{name}": round(x.median(), 1),
                      f"min_pen_{name}": round(x.min(), 1), f"max_pen_{name}": round(x.max(), 1)})
        for lvl in (25, 50, 75, 100):
            d[f"reached_{lvl}pct"] = _pct(g.max_penetration_pct >= lvl - 1e-9)
        d["completely_penetrated_pct"] = _pct(g.beyond_far_edge)
        rx = g[g.outcome.eq("reacted")]
        d["median_hours_tap_to_reaction"] = round(rx.hours_tap_to_end.median(), 1) if len(rx) else np.nan
        d["median_trading_days_to_touch"] = g.trading_days_to_touch.median()
        return d

    rows = []
    for th, gt in m.groupby("threshold", sort=False):
        for dname in ("all", "bullish", "bearish"):
            g = gt if dname == "all" else gt[gt.direction == dname]
            rows.append({"reaction": th, "direction": dname, "session": "all", **block(g)})
            for s in SESSION_ORDER:
                gs = g[g.touch_session == s]
                if len(gs):
                    rows.append({"reaction": th, "direction": dname, "session": s, **block(gs)})
    out = {"penetration": pd.DataFrame(rows)}

    t = touches[touches.touched]
    rows = []
    for dname in ("all", "bullish", "bearish"):
        g = t if dname == "all" else t[t.direction == dname]
        for col in ("trading_days_to_touch", "calendar_days_to_touch", "hours_to_touch"):
            x = g[col]
            rows.append({"direction": dname, "measure": col, "avg": round(x.mean(), 1),
                         "median": round(x.median(), 1), "min": round(x.min(), 2), "max": round(x.max(), 1)})
    out["time_to_touch"] = pd.DataFrame(rows)
    return out


DEFINITIONS = """## Definitions

- Daily candles: 18:00-17:00 New York futures day, built from 1-minute NQ back-adjusted at each roll.
- An FVG exists only after candle 3 closes. The search for the first tap starts at the next day's first bar.
- Touch = the first tap into the gap, followed by a reaction out of it in the gap's direction. No day
  or session time limit.
- Reaction = price moves R back in the gap's direction from the deepest point reached since the tap.
  Headline R = 50 NQ points. Also tested: 20 and 100 points, and 50% / 100% of the gap's size.
- Penetration = deepest point during the tap, before the reaction, measured from the near edge.
  Summary stats are capped at 100% of the gap. The per-FVG file keeps the uncapped values.
- Completely penetrated = traded beyond the far edge before reacting.
- Invalidated = a daily candle closed beyond the far edge before any reaction (episode ends there).
- Session = the session of the first tap: asia 18:00-00:00, london 00:00-07:00, ny_premarket
  07:00-09:30, ny_am 09:30-12:00, ny_lunch 12:00-13:30, ny_pm 13:30-17:00 (New York time).
- Time to touch = candle 3's close (17:00 New York) to the first tap.
- Within one 1-minute bar the order of high and low is unknown. When the reaction bar also makes a new
  extreme, the deeper value is counted (conservative) and `reaction_bar_ambiguous` is set.

"""


def run(data_dir: str | Path = "data/raw/NQ.v.0_ohlcv-1m",
        out_dir: str | Path = "results/nq_daily_fvg/1.1_first_touch") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    fvgs = detect_daily_fvgs(daily)
    touches = first_touch(raw, adj, offset, daily, fvgs)
    touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
    ep = reaction_episodes(adj, daily, touches)

    keep = ["fvg_id", "direction", "c1_date", "c2_date", "c3_date", "formation_date", "top", "bottom", "ce",
            "size_pts", "native_top", "native_bottom", "native_ce", "confirmed_at_utc", "touched",
            "touch_time_utc", "touch_time_ny", "touch_session", "touch_weekday", "trading_days_to_touch",
            "calendar_days_to_touch", "hours_to_touch", "touch_bar_open_vs_gap", "touch_crosses_roll"]
    base = touches[keep]
    default = ep[ep.threshold == _label(*DEFAULT)].drop(columns="threshold").add_prefix("r50_") \
        .rename(columns={"r50_fvg_id": "fvg_id"})
    wide = base.merge(default, on="fvg_id", how="left")
    wide.to_csv(out_dir / "fvgs.csv", index=False)
    wide.to_parquet(out_dir / "fvgs.parquet", index=False)
    ep.merge(base[["fvg_id", "direction", "touch_session"]], on="fvg_id") \
        .to_csv(out_dir / "touch_episodes_all_thresholds.csv", index=False)

    tables = summarize(ep, touches)
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("# NQ daily FVG first touch and reaction (study 1.1)\n\n")
        f.write(f"Data: {raw.index[0]} to {raw.index[-1]} UTC, {len(raw):,} 1-minute bars, "
                f"{len(daily)} trading days. {len(touches)} daily FVGs, "
                f"{int(touches.touched.sum())} tapped, {int((~touches.touched).sum())} never tapped.\n\n")
        f.write(DEFINITIONS)
        for name, t in tables.items():
            t.to_csv(out_dir / f"summary_{name}.csv", index=False)
            f.write(f"## {name}\n\n{_md(t)}\n\n")
    return {"touches": touches, "episodes": ep, "tables": tables}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 250)
    for k, v in res["tables"].items():
        print(f"\n== {k} ==")
        print(v.to_string(index=False))
