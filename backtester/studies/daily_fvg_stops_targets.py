"""Studies 1.4 + 1.5: stop-loss and take-profit grid on the first tap of clean daily FVGs (NQ).

Every combination of
  entry  : the 10 levels from 1.3 (gap edge ... 100% deep)
  stop   : fixed 5..200 pts; beyond the far edge (+1 tick, +5, +10, +20 pts buffer);
           daily ATR(14) x 0.10 / 0.15 / 0.20 / 0.30 (ATR known at candle 3's close)
  target : fixed 10..300 pts; 0.5R .. 5R (R = entry-to-stop distance)
is simulated on 1-minute bars, one NQ contract per setup.

Execution rules (same spirit as the engine's defaults):
  - Limit entry fills only if price trades 1 tick THROUGH the entry price (or the bar
    opens beyond it, then at the open). The order is live from the first tap until
    price has bounced 25 pts beyond the gap edge; if a bar does both, it's a miss.
  - Target (limit) also needs 1 tick through. Stop fills at the stop price minus 1 tick
    of slippage (or at the open if a bar gaps past it).
  - If stop and target are inside the same 1-minute bar, the STOP is assumed first.
  - On the fill bar only the stop can trigger (its high may have printed before the fill).
  - If neither is hit within 20 trading days, the trade is closed at that bar's close.
  - Commission $2.50 per side (PLACEHOLDER until the real broker rate is known).
  - Rollover: prices are back-adjusted; a trade open across a contract roll pays one
    extra round turn (commission + 1 tick) for rolling the position.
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

TICK = 0.25
POINT_VALUE = 20.0
COMMISSION_SIDE = 2.50            # $ per side, placeholder
RT_COST_PTS = 2 * COMMISSION_SIDE / POINT_VALUE
STOP_SLIP_PTS = 1 * TICK
ROLL_COST_PTS = RT_COST_PTS + TICK
CANCEL = 25.0
MIN_LIQ_DIST = 10.0   # a liquidity target must be at least this far beyond the entry
CAP_DAYS = 20
TRAIN_END = pd.Timestamp("2025-01-01")  # train = 2021-12..2024, test = 2025-2026

LEVELS = [("touch", "pts", 0), ("5pts", "pts", 5), ("10pts", "pts", 10), ("20pts", "pts", 20),
          ("30pts", "pts", 30), ("40pts", "pts", 40), ("25pct", "pct", 0.25), ("50pct_CE", "pct", 0.50),
          ("75pct", "pct", 0.75), ("100pct", "pct", 1.0)]
FIXED_STOPS = [5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 100, 150, 200]
FAR_EDGE_BUFFERS = [TICK, 5, 10, 20]
ATR_MULTS = [0.10, 0.15, 0.20, 0.30]
FIXED_TARGETS = [10, 20, 30, 40, 50, 60, 75, 100, 125, 150, 200, 300]
R_TARGETS = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5]


def stop_specs():
    out = [(f"fixed_{s}", "fixed", s) for s in FIXED_STOPS]
    out += [("far_edge_1tick" if b == TICK else f"far_edge_+{int(b)}", "far", b) for b in FAR_EDGE_BUFFERS]
    out += [(f"atr_x{m:.2f}", "atr", m) for m in ATR_MULTS]
    return out


def target_specs():
    return [(f"fixed_{t}", "fixed", t) for t in FIXED_TARGETS] + [(f"{r:g}R", "r", r) for r in R_TARGETS]


def daily_atr(daily: pd.DataFrame, n: int = 14) -> np.ndarray:
    h, l, c = daily["high"].to_numpy(), daily["low"].to_numpy(), daily["close"].to_numpy()
    prev = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.c_[h - l, np.abs(h - prev), np.abs(l - prev)], axis=1)
    return pd.Series(tr).rolling(n).mean().to_numpy()   # value at day k uses days k-n+1..k


def find_fills(adj, daily, touches):
    """One row per (FVG, entry level) that filled, with the arrays needed to simulate exits."""
    o, h, l = adj["open"].to_numpy(), adj["high"].to_numpy(), adj["low"].to_numpy()
    day_first_i, day_last_i = daily["first_i"].to_numpy(), daily["last_i"].to_numpy()
    atr = daily_atr(daily)
    day_pos = {d.date(): i for i, d in enumerate(daily.index)}
    fills, missed = [], []
    for r in touches[touches.touched].itertuples(index=False):
        t0 = int(adj.index.searchsorted(pd.Timestamp(r.touch_time_utc)))
        bull = r.direction == "bullish"
        sgn = 1 if bull else -1
        L, H, O = (l, h, o) if bull else (-h, -l, -o)
        near, far = (r.top, r.bottom) if bull else (-r.bottom, -r.top)
        td_k = int(np.searchsorted(day_first_i, t0, side="right") - 1)
        cap = day_last_i[min(td_k + CAP_DAYS - 1, len(day_last_i) - 1)] + 1
        away = H[t0 + 1:cap] >= near + CANCEL
        cancel_bar = t0 + 1 + int(np.argmax(away)) if away.any() else cap - 1
        k3 = day_pos[r.formation_date] if not isinstance(r.formation_date, str) else day_pos[pd.Timestamp(r.formation_date).date()]
        for name, kind, v in LEVELS:
            depth = v if kind == "pts" else v * r.size_pts
            if kind == "pts" and depth > r.size_pts + 1e-9:
                continue
            E = near - depth
            seg = L[t0:cancel_bar + 1] <= E - TICK
            if not seg.any():
                missed.append((r.fvg_id, name))
                continue
            f = t0 + int(np.argmax(seg))
            if f == cancel_bar and f > t0:
                missed.append((r.fvg_id, name))
                continue
            px = min(E, O[f])  # gapped through the limit -> filled at the open (better)
            fills.append({"fvg_id": r.fvg_id, "direction": r.direction, "sgn": sgn, "level": name,
                          "touch_session": r.touch_session, "fill_bar": f, "cap": cap, "entry": px,
                          "far": far, "atr": atr[k3], "size_pts": r.size_pts})
    return pd.DataFrame(fills), missed


def simulate(adj, raw, fills: pd.DataFrame, stops=None, targets=None) -> pd.DataFrame:
    o, h, l, c = (adj[x].to_numpy() for x in ("open", "high", "low", "close"))
    inst = raw["instrument_id"].to_numpy()
    t_ns = adj.index.asi8
    ny = adj.index.tz_convert("America/New_York")
    stops = stops or stop_specs()
    targets = targets or target_specs()
    rows = []
    for fr in fills.itertuples(index=False):
        f, cap, E, sgn = fr.fill_bar, fr.cap, fr.entry, fr.sgn
        L, H, O, C = (l, h, o, c) if sgn == 1 else (-h, -l, -o, -c)
        Ls, Hs, Os = L[f:cap], H[f:cap].copy(), O[f:cap]
        Hs[0] = -np.inf                                 # no target on the fill bar
        cmin = np.minimum.accumulate(Ls)                # for stop search
        cmax = np.maximum.accumulate(Hs)                # for target search
        n = len(Ls)
        for sname, skind, sv in stops:
            if skind == "fixed":
                dist = sv
            elif skind == "far":
                dist = E - fr.far + sv
            elif skind == "atr":
                dist = sv * fr.atr
            elif skind == "ifvg":       # beyond the inverted lower-timeframe FVG
                dist = E - fr.ifvg_bot + sv
            elif skind == "swing":      # beyond the extreme from the tap to the inversion candle
                dist = E - fr.swing + sv
            else:
                raise ValueError(skind)
            if not np.isfinite(dist) or dist <= 0:
                continue
            S = E - dist
            si = int(np.searchsorted(-cmin, -S, side="left"))     # first j with cmin <= S
            for tname, tkind, tv in targets:
                if tkind == "fixed":
                    T = E + tv
                elif tkind == "r":
                    T = E + tv * dist
                else:                    # "col": a per-trade price level stored on the fill row
                    T = getattr(fr, tv)
                    if not np.isfinite(T) or T < E + MIN_LIQ_DIST:
                        continue
                ti = int(np.searchsorted(cmax, T + TICK, side="left"))  # first j with cmax >= T + tick
                amb = False
                if si < n and si <= ti:
                    j = si
                    exit_px = min(S, Os[j]) - STOP_SLIP_PTS if j > 0 else S - STOP_SLIP_PTS
                    outcome = "stop"
                    amb = bool(H[f + j] >= T + TICK)    # target also traded in the stop minute: order unknown
                elif ti < n:
                    j, exit_px, outcome = ti, T, "target"
                else:
                    j, exit_px, outcome = n - 1, C[f + n - 1], "time"
                rolls = int(inst[f + j] != inst[f])
                pnl = exit_px - E - RT_COST_PTS - rolls * ROLL_COST_PTS
                mae = E - cmin[j]                       # drawdown: worst move against the entry
                mfe = max(cmax[j] - E, 0.0)             # run: best move in favour (after the fill minute)
                rows.append((fr.fvg_id, fr.level, sname, tname, outcome, dist, pnl, t_ns[f], t_ns[f + j],
                             mae, mfe, amb))
    out = pd.DataFrame(rows, columns=["fvg_id", "entry", "stop", "target", "outcome", "stop_dist_pts",
                                      "pnl_pts", "entry_ns", "exit_ns", "drawdown_pts", "run_pts",
                                      "same_minute_stop_and_target"])
    out["entry_time"] = pd.to_datetime(out.entry_ns, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    out["exit_time"] = pd.to_datetime(out.exit_ns, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    out["pnl_usd"] = out.pnl_pts * POINT_VALUE
    meta = fills[["fvg_id", "level", "direction", "touch_session"]].rename(columns={"level": "entry"})
    return out.drop(columns=["entry_ns", "exit_ns"]).merge(meta, on=["fvg_id", "entry"])


def _metrics(g: pd.DataFrame, months: float) -> dict:
    p = g.pnl_usd.to_numpy()
    if not len(p):
        return {"trades": 0}
    order = np.argsort(g.exit_time.to_numpy(), kind="stable")
    eq = np.cumsum(p[order])
    dd = float((np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max())
    wins, losses = p[p > 0], p[p <= 0]
    streak = best = 0
    for x in p[order]:
        streak = streak + 1 if x <= 0 else 0
        best = max(best, streak)
    return {"trades": len(p), "trades_per_month": round(len(p) / months, 2),
            "win_rate_pct": round(100 * len(wins) / len(p), 1),
            "avg_win_usd": round(wins.mean(), 0) if len(wins) else 0.0,
            "avg_loss_usd": round(losses.mean(), 0) if len(losses) else 0.0,
            "expectancy_usd": round(p.mean(), 1), "expectancy_pts": round(p.mean() / POINT_VALUE, 2),
            "total_usd": round(p.sum(), 0),
            "profit_factor": round(wins.sum() / -losses.sum(), 2) if losses.sum() < 0 else np.inf,
            "max_account_drawdown_usd": round(dd, 0), "max_losing_streak": best,
            "time_exits_pct": round(100 * (g.outcome == "time").mean(), 1)}


def summarize(trades: pd.DataFrame, setups: int, months: float, train_m: float, test_m: float):
    trades = trades.assign(year=trades.entry_time.dt.year, is_train=trades.entry_time < TRAIN_END)
    keys = ["entry", "stop", "target"]
    rows = []
    for k, g in trades.groupby(keys, sort=False):
        m = _metrics(g, months)
        tr, te = g[g.is_train], g[~g.is_train]
        yearly = g[g.year >= 2022].groupby("year").pnl_usd.sum()
        rows.append({**dict(zip(keys, k)), **m,
                     "per_setup_usd": round(g.pnl_usd.sum() / setups, 1),
                     "train_trades": len(tr), "train_expectancy_usd": round(tr.pnl_usd.mean(), 1) if len(tr) else np.nan,
                     "test_trades": len(te), "test_expectancy_usd": round(te.pnl_usd.mean(), 1) if len(te) else np.nan,
                     "test_total_usd": round(te.pnl_usd.sum(), 0),
                     "years_profitable": f"{int((yearly > 0).sum())}/{len(yearly)}",
                     "worst_year_usd": round(yearly.min(), 0) if len(yearly) else np.nan,
                     **{f"y{y}_usd": round(v, 0) for y, v in yearly.items()}})
    grid = pd.DataFrame(rows)
    grid["all_years_profitable"] = grid.years_profitable.str.split("/").apply(lambda x: x[0] == x[1])
    return grid


DEFINITIONS = f"""## How the test works (simple)

- Setups: the first tap of every clean daily FVG on NQ, Dec 2021 to Dec 2026, one contract per trade.
- Entry: a limit order at one of the 10 levels from 1.3. It only fills if price trades 1 tick past it.
  It is cancelled once price bounces {CANCEL:.0f} pts away from the gap without filling (missed trade).
- Stop: fixed points; just beyond the far edge of the gap (1 tick, +5, +10, +20 pts); or a share of the
  daily ATR(14) known when the gap formed. Stops get 1 tick of slippage.
- Target: fixed points, or a multiple of the stop distance (R). Targets need 1 tick through to fill.
- If stop and target are hit inside the same 1-minute candle, the stop is counted (worst case).
- If neither is hit in 20 trading days, the trade closes at market.
- Costs: ${COMMISSION_SIDE:.2f} commission per side (PLACEHOLDER, replace with your broker's rate),
  stop slippage 1 tick, and an extra round turn if a trade is held through a contract roll.
- Expectancy = average profit per trade after costs. Profit factor = gross wins / gross losses.
- Max account drawdown = biggest drop of the running P&L (trades in exit order).
- Overfitting check: TRAIN = trades before 2025, TEST = 2025-2026. Combos are picked on TRAIN only;
  TEST shows if the edge held on data they were not chosen on. Year-by-year results are also shown.

"""


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir="results/nq_daily_fvg/1.4_1.5_stops_targets") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    touches = first_touch(raw, adj, offset, daily, detect_daily_fvgs(daily))
    touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
    fills, missed = find_fills(adj, daily, touches)
    trades = simulate(adj, raw, fills)
    trades.to_parquet(out_dir / "all_trades.parquet", index=False)

    first, last = adj.index[0], adj.index[-1]
    months = (last - first).days / 30.44
    train_m = (TRAIN_END.tz_localize("UTC") - first).days / 30.44
    grid = summarize(trades, int(touches.touched.sum()), months, train_m, months - train_m)
    grid.to_csv(out_dir / "all_combinations.csv", index=False)

    # picks made on TRAIN only (need enough trades), then shown on TEST
    ok = grid[(grid.train_trades >= 60) & (grid.test_trades >= 20)]
    picks = ok.sort_values("train_expectancy_usd", ascending=False).head(25)
    robust = ok[ok.all_years_profitable & (ok.test_expectancy_usd > 0)] \
        .sort_values("total_usd", ascending=False).head(25)
    by_entry = grid.loc[grid.groupby("entry").expectancy_usd.idxmax()]
    by_stop = grid.loc[grid.groupby("stop").expectancy_usd.idxmax()]
    by_target = grid.loc[grid.groupby("target").expectancy_usd.idxmax()]
    cols = ["entry", "stop", "target", "trades", "trades_per_month", "win_rate_pct", "avg_win_usd", "avg_loss_usd",
            "expectancy_usd", "profit_factor", "total_usd", "max_account_drawdown_usd", "max_losing_streak",
            "train_expectancy_usd", "test_expectancy_usd", "years_profitable", "worst_year_usd"]
    tables = {"top25_chosen_on_train_then_tested": picks[cols],
              "robust_every_year_profitable": robust[cols],
              "best_stop_target_for_each_entry": by_entry[cols],
              "best_entry_target_for_each_stop": by_stop[cols],
              "best_entry_stop_for_each_target": by_target[cols]}
    # direction / session breakdown for the robust top 5
    top = robust.head(5)[["entry", "stop", "target"]]
    bd = []
    sub = trades.merge(top, on=["entry", "stop", "target"])
    for k, g in sub.groupby(["entry", "stop", "target"], sort=False):
        for dname in ("bullish", "bearish"):
            gd = g[g.direction == dname]
            bd.append({"entry": k[0], "stop": k[1], "target": k[2], "split": dname, **_metrics(gd, months)})
        for s in SESSION_ORDER:
            gs = g[g.touch_session == s]
            if len(gs):
                bd.append({"entry": k[0], "stop": k[1], "target": k[2], "split": s, **_metrics(gs, months)})
    tables["robust_top5_by_direction_and_session"] = pd.DataFrame(bd)
    sub.to_csv(out_dir / "robust_top5_trades.csv", index=False)

    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("# NQ daily FVG, studies 1.4 + 1.5: stops and targets\n\n")
        f.write(f"{int(touches.touched.sum())} setups, {len(grid):,} entry/stop/target combinations, "
                f"{len(trades):,} simulated trades.\n\n")
        f.write(DEFINITIONS)
        for name, t in tables.items():
            t.to_csv(out_dir / f"{name}.csv", index=False)
            f.write(f"## {name}\n\n{_md(t)}\n\n")
    return {"grid": grid, "trades": trades, "tables": tables}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 320)
    pd.set_option("display.max_columns", 40)
    for k, v in res["tables"].items():
        print(f"\n== {k} ==")
        print(v.head(15).to_string(index=False))
