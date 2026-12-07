"""Test 2: first tap of a clean daily FVG + lower-timeframe inversion (IFVG) confirmation (NQ).

After the first tap of a clean daily FVG, wait for an OPPOSING lower-timeframe FVG to be
inverted: for a bullish daily gap, an LTF candle must CLOSE above the top of a bearish LTF
FVG; for a bearish daily gap, an LTF candle must close below the bottom of a bullish LTF FVG.

Which LTF FVGs count: opposing FVGs whose third candle closed no earlier than LOOKBACK_MIN
minutes before the tap (they usually form on the drop into the daily gap), and that had
NOT already been inverted before the tap. The inverting candle must close after the tap,
within WAIT_MIN minutes of the tap and before the daily gap is invalidated (a daily close
beyond its far edge). If several FVGs are inverted by the same candle, the most recently
formed one is used.

Entry models (per timeframe 1m / 3m / 5m / 15m):
  A  market order at the open of the next 1-minute bar after the inverting candle closes,
     plus 1 tick slippage.
  B  limit at the inverted FVG's near edge (bullish: its top) after the inversion.
  C  limit at the inverted FVG's 50% midpoint (CE).
  Limits need 1 tick through and must fill within WAIT_MIN minutes of the tap.
Model D (multi-timeframe): all listed timeframes must have inverted (each after the tap);
the setup triggers when the last one does. Tested as immediate (A) and as a retest (B) of
the HIGHEST timeframe's inverted FVG. Combos: 1m+5m, 5m+15m, 1m+5m+15m.

Exits use the exact stop/target grid and cost rules of 1.4/1.5 (daily_fvg_stops_targets).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs, first_touch

TFS = [1, 3, 5, 15]
LOOKBACK_MIN = 240
WAIT_MIN = 1440
MULTI = [(1, 5), (5, 15), (1, 5, 15)]


def ltf_bars(adj: pd.DataFrame, m: int) -> dict:
    """Clock-aligned m-minute bars from 1-minute bars, with the 1m index of each bar's first/last minute."""
    key = adj.index.asi8 // (m * 60_000_000_000)
    start = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    last = np.r_[start[1:] - 1, len(key) - 1]
    o, h, l, c = (adj[x].to_numpy() for x in ("open", "high", "low", "close"))
    return {"o": o[start], "h": np.maximum.reduceat(h, start), "l": np.minimum.reduceat(l, start),
            "c": c[last], "first": start, "last": last}


def find_inversion(B: dict, sgn: int, t0: int, wend: int, lb_start: int):
    """First LTF bar (by 1m close index) that inverts an opposing FVG after the tap.

    Works in the bullish frame (bearish setups mirror prices). Returns
    (close_1m_index, fvg_top, fvg_bottom) in the bullish frame, or None.
    """
    first, last = B["first"], B["last"]
    a = int(np.searchsorted(last, lb_start, side="left"))
    b = int(np.searchsorted(first, wend, side="right"))
    if b - a < 4:
        return None
    if sgn == 1:
        H, L, C = B["h"][a:b], B["l"][a:b], B["c"][a:b]
    else:
        H, L, C = -B["l"][a:b], -B["h"][a:b], -B["c"][a:b]
    lst = last[a:b]
    # opposing FVG in the bullish frame = "bearish": high(k) < low(k-2); zone [high(k), low(k-2)]
    ks = np.flatnonzero(H[2:] < L[:-2]) + 2
    best = None
    for k in ks:
        top, bot = L[k - 2], H[k]
        after = np.flatnonzero(C[k + 1:] > top) + k + 1
        if not len(after):
            continue
        j = after[0]
        if lst[j] <= t0:          # already inverted at or before the tap: not a fresh inversion
            continue
        cand = (int(lst[j]), -k, top, bot)
        if best is None or cand < best:   # earliest inversion; ties -> most recently formed FVG
            best = cand
    if best is None:
        return None
    return best[0], best[2], best[3]


def build_entries(adj, daily, touches, tfs=TFS, multi=MULTI, conf_min=None, block_end=None,
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """conf_min: max minutes from the tap to the inverting candle's close (None = WAIT_MIN,
    "eos" = end of the session the tap happened in, needs block_end)."""
    o, h, l = adj["open"].to_numpy(), adj["high"].to_numpy(), adj["low"].to_numpy()
    t_ns = adj.index.asi8
    n = len(adj)
    day_first_i, day_last_i = daily["first_i"].to_numpy(), daily["last_i"].to_numpy()
    atr = st.daily_atr(daily)
    day_pos = {d.date(): i for i, d in enumerate(daily.index)}
    bars = {m: ltf_bars(adj, m) for m in tfs}
    fills, status = [], []
    for r in touches[touches.touched].itertuples(index=False):
        t0 = int(adj.index.searchsorted(pd.Timestamp(r.touch_time_utc)))
        sgn = 1 if r.direction == "bullish" else -1
        L, O = (l, o) if sgn == 1 else (-h, -o)
        far = r.bottom if sgn == 1 else -r.top
        td_k = int(np.searchsorted(day_first_i, t0, side="right") - 1)
        cap = day_last_i[min(td_k + st.CAP_DAYS - 1, len(day_last_i) - 1)] + 1
        dclose = daily["close"].to_numpy()[td_k:] * sgn
        inv = dclose < far
        inv_bar = day_last_i[td_k + int(np.argmax(inv))] if inv.any() else n - 1
        wend = min(int(np.searchsorted(t_ns, t_ns[t0] + WAIT_MIN * 60_000_000_000)) - 1, inv_bar, n - 1)
        lb_start = int(np.searchsorted(t_ns, t_ns[t0] - LOOKBACK_MIN * 60_000_000_000))
        base = {"fvg_id": r.fvg_id, "direction": r.direction, "sgn": sgn, "touch_session": r.touch_session,
                "cap": cap, "far": far, "atr": atr[day_pos[r.formation_date]], "size_pts": r.size_pts}
        if conf_min is None:
            conf_end = wend
        elif conf_min == "eos":
            conf_end = min(int(block_end[t0]), wend)
        else:
            conf_end = min(int(np.searchsorted(t_ns, t_ns[t0] + conf_min * 60_000_000_000)) - 1, wend)
        invs = {m: find_inversion(bars[m], sgn, t0, wend, lb_start) for m in tfs}
        invs = {m: (v if v is not None and v[0] <= conf_end else None) for m, v in invs.items()}

        def add(model, res, f=None, px=None, why=None):
            status.append({"fvg_id": r.fvg_id, "direction": r.direction, "touch_session": r.touch_session,
                           "model": model, "traded": f is not None, "reason": why or "filled"})
            if f is not None:
                cb_, top_, bot_ = res
                fills.append({**base, "level": model, "fill_bar": f, "entry": px,
                              "minutes_tap_to_entry": (t_ns[f] - t_ns[t0]) / 60e9,
                              # bullish-frame levels for inversion-based stops
                              "ifvg_top": top_, "ifvg_bot": bot_,
                              "swing": float(L[t0:cb_ + 1].min())})

        def market(after_close):
            f = after_close + 1
            return (f, O[f] + st.TICK) if f <= wend and f < cap else (None, None)

        def limit(after_close, price):
            s = after_close + 1
            if s > wend:
                return None, None
            hit = L[s:wend + 1] <= price - st.TICK
            if not hit.any():
                return None, None
            f = s + int(np.argmax(hit))
            return f, min(price, O[f])

        for m in tfs:
            res = invs[m]
            if res is None:
                for mod in "ABC":
                    add(f"{mod}_{m}m", None, why="no_inversion")
                continue
            cb, top, bot = res
            f, px = market(cb)
            add(f"A_{m}m", res, f, px, None if f is not None else "too_late")
            f, px = limit(cb, top)
            add(f"B_{m}m", res, f, px, None if f is not None else "no_retest")
            f, px = limit(cb, (top + bot) / 2)
            add(f"C_{m}m", res, f, px, None if f is not None else "no_retest")

        for combo in multi:
            name = "+".join(f"{m}m" for m in combo)
            if any(invs[m] is None for m in combo):
                add(f"D_A_{name}", None, why="no_inversion")
                add(f"D_B_{name}", None, why="no_inversion")
                continue
            trig = max(invs[m][0] for m in combo)
            f, px = market(trig)
            hi_tf = max(combo)
            dres = (trig, invs[hi_tf][1], invs[hi_tf][2])
            add(f"D_A_{name}", dres, f, px, None if f is not None else "too_late")
            f, px = limit(trig, invs[hi_tf][1])
            add(f"D_B_{name}", dres, f, px, None if f is not None else "no_retest")
    return pd.DataFrame(fills), pd.DataFrame(status)


COMPARE = [("far_edge_+5", "1R"), ("far_edge_+20", "1R"), ("far_edge_+5", "2R"), ("far_edge_+5", "5R"),
           ("far_edge_+10", "4R"), ("fixed_30", "2R"), ("fixed_50", "fixed_100"), ("atr_x0.15", "2R")]


DEFINITIONS = f"""## How Test 2 works (simple)

- Same setups as Test 1: the first tap of every clean daily FVG on NQ (305 taps, Dec 2021 to Dec 2026).
- After the tap we WAIT for a lower-timeframe inversion: for a buy setup, a 1/3/5/15-minute candle must
  close above a bearish FVG on that timeframe; for a sell setup, close below a bullish FVG.
  The FVG can have formed up to {LOOKBACK_MIN // 60} hours before the tap (usually on the drop into the daily gap) and
  must not have been inverted already. The inversion must happen within 24 hours of the tap and before a
  daily candle closes past the far edge of the daily gap.
- Model A: buy/sell at the next 1-minute open after the inversion candle closes (+1 tick slippage).
- Model B: limit order back at the edge of the inverted FVG (the retest).
- Model C: limit order at the 50% midpoint of the inverted FVG.
- Model D: needs inversions on several timeframes (1m+5m, 5m+15m, 1m+5m+15m). D_A enters right away when
  the last one prints; D_B waits for a retest of the higher timeframe's inverted FVG. The spec line was cut
  off ("requiring both a 5-minute ..."); it was read as "both a 5-minute and a 1-minute inversion, then a retest".
- Stops, targets, costs: exactly the 1.4/1.5 grid and rules ($2.50/side commission PLACEHOLDER, 1 tick stop
  slippage, limits need 1 tick through, stop counted first if both hit in the same minute, 20-day time exit).
- Test 1 rows (touch, 5pts, 10pts, 30pts) are the direct limit entries at the daily gap, for comparison.
- Train = trades before 2025, Test = 2025-2026 (data the picks were not chosen on).

"""


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", out_dir="results/nq_daily_fvg/test2_ifvg") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    daily = build_daily(adj)
    touches = first_touch(raw, adj, offset, daily, detect_daily_fvgs(daily))
    touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
    setups = int(touches.touched.sum())
    fills, status = build_entries(adj, daily, touches)
    status.to_csv(out_dir / "entry_status_per_setup.csv", index=False)
    fills.to_csv(out_dir / "entries.csv", index=False)
    trades = st.simulate(adj, raw, fills)
    trades.to_parquet(out_dir / "all_trades.parquet", index=False)

    months = (adj.index[-1] - adj.index[0]).days / 30.44
    grid = st.summarize(trades, setups, months, 0, 0)
    t1 = pd.read_csv(Path(out_dir).parent / "1.4_1.5_stops_targets" / "all_combinations.csv")
    t1 = t1[t1.entry.isin(["touch", "5pts", "10pts", "30pts"])].assign(test="Test1_direct")
    grid = grid.assign(test="Test2_ifvg")
    both = pd.concat([grid, t1], ignore_index=True)
    both.to_csv(out_dir / "all_combinations_with_test1.csv", index=False)

    # trades given up per model
    cnt = status.groupby("model").agg(trades=("traded", "sum"),
                                      no_inversion=("reason", lambda x: (x == "no_inversion").sum()),
                                      no_retest=("reason", lambda x: (x == "no_retest").sum()),
                                      too_late=("reason", lambda x: (x == "too_late").sum())).reset_index()
    cnt["setups"] = setups
    cnt["trades_given_up"] = setups - cnt.trades
    cnt["taken_pct"] = (100 * cnt.trades / setups).round(1)
    wait = fills.groupby("level").minutes_tap_to_entry.median().round(0).rename("median_minutes_tap_to_entry")
    cnt = cnt.merge(wait, left_on="model", right_index=True, how="left")
    order = [f"{a}_{m}m" for m in TFS for a in "ABC"] + [f"D_{a}_{'+'.join(f'{m}m' for m in c)}" for c in MULTI for a in "AB"]
    cnt = cnt.set_index("model").reindex(order).reset_index()

    cols = ["test", "entry", "stop", "target", "trades", "trades_per_month", "win_rate_pct", "avg_win_usd",
            "avg_loss_usd", "expectancy_usd", "profit_factor", "total_usd", "max_account_drawdown_usd",
            "max_losing_streak", "train_expectancy_usd", "test_expectancy_usd", "years_profitable", "worst_year_usd"]
    head2head = []
    for s, t in COMPARE:
        x = both[(both.stop == s) & (both.target == t)].sort_values("expectancy_usd", ascending=False)
        head2head.append(x[cols])
    head2head = pd.concat(head2head, ignore_index=True)

    ok = both[(both.train_trades >= 40) & (both.test_trades >= 15)]
    picks = ok.sort_values("train_expectancy_usd", ascending=False).head(30)[cols]
    robust = ok[ok.all_years_profitable & (ok.test_expectancy_usd > 0)].sort_values("total_usd", ascending=False).head(30)[cols]
    best_per_model = both.loc[both[both.trades >= 40].groupby("entry").expectancy_usd.idxmax()].sort_values(
        "expectancy_usd", ascending=False)[cols]

    tables = {"trades_taken_and_given_up": cnt, "head_to_head_same_stop_target": head2head,
              "best_combo_per_entry_model": best_per_model, "top30_chosen_on_train_then_tested": picks,
              "robust_every_year_profitable": robust}
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("# NQ daily FVG, Test 2: lower-timeframe inversion (IFVG) confirmation\n\n")
        f.write(f"{setups} setups, {len(grid):,} Test 2 combinations, {len(trades):,} simulated trades.\n\n")
        f.write(DEFINITIONS)
        for name, t in tables.items():
            t.to_csv(out_dir / f"{name}.csv", index=False)
            f.write(f"## {name}\n\n{_md(t)}\n\n")
    return {"tables": tables, "grid": both, "trades": trades, "status": status}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    for k, v in res["tables"].items():
        print(f"\n== {k} ==")
        print(v.head(40).to_string(index=False))
