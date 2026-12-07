"""Test 3: ICT entry models triggered by the first tap of a clean daily FVG (NQ).

Every model starts from the same setup: the first 1-minute tap into a clean daily FVG.
All rules are written for a BULLISH daily gap (look for longs). Bearish gaps use the exact
mirror image (prices are negated, so highs become lows). The model runs on lower-timeframe
(LTF) bars of 1, 3, 5 or 15 minutes, clock-aligned, built from the back-adjusted 1-minute data.

Common rules (all models)
  - Search window: from the tap until 24h later, or until a daily candle closes beyond the
    daily gap's far edge (gap invalidated), whichever is first.
  - Pre-tap context may be used (lookback 4h before the tap) for swing points, FVGs and lows.
  - A pattern only counts once its last candle has CLOSED. No future bars are used.
  - "Swing low/high" = 3-candle fractal (middle candle's low below both neighbours),
    confirmed when the candle after it closes.
  - Stop for every model = lowest low from the tap to the signal candle (the reaction swing),
    minus a buffer (5 or 10 pts). Same idea as the Test 2 swing stop, so models compare fairly.
  - Market entries: next 1-minute open after the signal candle closes, + 1 tick slippage.
    Limit entries: need 1 tick through; cancelled if price hits the stop level first or the
    window ends.
  - Exits, costs, out-of-sample split: as in Tests 1-2 (daily_fvg_stops_targets).

MODEL DEFINITIONS (bullish case)
  1  FVG          First bullish LTF FVG whose 3rd candle closes after the tap
                  (low[k] > high[k-2]). Limit at its top (near edge).
  2  IFVG         Test 2 model B: a close above a bearish LTF FVG (formed up to 4h before the
                  tap, not inverted before it). Limit at the inverted FVG's top.
  3  CE           Same FVG as model 1. Limit at its 50% midpoint.
  4  MSS          Let LOW = lowest low since the tap. REF = the most recent confirmed swing
                  high formed before LOW. MSS = first close above REF after LOW. Market entry.
  5  MSS_FVG      After an MSS, the first bullish FVG formed in the move up (its 1st candle
                  at or after LOW, 3rd candle no later than 2 candles after the MSS candle).
                  Limit at its top.
  6  CISD         DOWNRUN = the run of consecutive down-close candles ending at (or just
                  before) the LOW candle. CISD = first close above the OPEN of the first candle
                  of that run. Market entry.
  7  SWEEP_DISP   SWEEP = first candle after the tap that trades below an untaken confirmed
                  swing low (from the 4h lookback or after). Then within 3 candles a
                  displacement candle: up-close, body >= 2x the median body of the previous 20
                  candles, closing above the swept low. Market entry.
  8  SWEEP_MSS    A SWEEP (as 7) followed by an MSS (as 4). Market entry.
  9  OB           After an MSS: the last down-close candle at or before LOW. Limit at its
                  open (top of its body).
  10 BREAKER      After an MSS: PL = the most recent confirmed swing low formed before REF.
                  If LOW went below PL (lower low = liquidity taken): the last up-close candle at
                  or before REF is the breaker. Limit at its high.
  11 MITIGATION   Same as 10 but LOW stayed ABOVE PL (higher low, no liquidity taken).
                  RESULT: 0 trades. On the FIRST tap of a clean gap, the tap itself always makes a
                  new low below every earlier swing low, so the shift is always a breaker, never a
                  mitigation block. Kept in the code for later tests (e.g. second taps).
  12 BPR          First bullish FVG after the tap that overlaps a bearish FVG formed earlier
                  (within the lookback). Limit at the top of the overlap.
  13 OTE          After an MSS: leg = LOW to the highest high since LOW (updated each candle).
                  Limit at 70.5% retracement of that leg (between the 62% and 79% OTE levels),
                  using only the high of earlier candles.
  14 SMT_MSS      SMT: after the tap, NQ trades below its lowest low of the 4h lookback while
                  ES has NOT traded below its own lookback low (or ES does and NQ doesn't).
                  Then an MSS (as 4) after that divergence. Market entry. (NQ vs ES only.)
  15 ICT2022      SWEEP (as 7) of a swing low by LOW, then MSS, then the MSS_FVG (as 5).
                  Limit at the FVG top.
  16 SILVER_BULLET First bullish FVG whose 3rd candle closes inside 03:00-04:00, 10:00-11:00 or
                  14:00-15:00 New York, after the tap. Limit at its top; must fill inside the
                  same hour.
  17 UNICORN      A BREAKER (as 10) whose zone (low..high of that candle) overlaps the MSS_FVG
                  (as 5). Limit at the top of the overlap.
  18 TURTLE_SOUP  SWEEP of an untaken swing low, and that candle or the next one closes back
                  above the swept low. Market entry.
  19 PO3          On the tap's trading day: price is below that day's 18:00 open
                  (manipulation), then a candle closes back above the day's open. Market entry.
  21 OPENING_RANGE First New York session (09:30-16:00) whose 09:30-10:00 range finishes after
                  the tap: first candle after 10:00 closing above the opening-range high.
                  Market entry.
  22 REJECTION    First candle after the tap that makes the lowest low since the tap with a
                  lower wick >= 2x its body and >= 50% of its range. Limit at the bottom of its
                  body.
  24 VOLUME_IMB   First pair of up-close candles after the tap where the 2nd opens above the
                  1st's close (gap between bodies). Limit at the 2nd candle's open.

NOT TESTED (no objective, programmable definition without judgment)
  20 Market Maker Buy/Sell Model (multi-stage, curve and "smart money reversal" are visual).
  23 Propulsion Block (needs a judgment of which earlier OB the candle "trades into").
  21b Opening gap models (NDOG/NWOG) as entries: used only as context, not as a trigger.
  25 "Other" models: none added.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.sessions import NY, trading_day
from backtester.studies import daily_fvg_stops_targets as st
from backtester.studies.daily_fvg_first_touch import _md, build_daily, detect_daily_fvgs, first_touch
from backtester.studies.daily_fvg_ifvg import find_inversion, ltf_bars
from backtester.studies.daily_fvg_timing_liquidity import add_liquidity

TFS = [1, 3, 5, 15]
LOOKBACK_MIN = 240
WAIT_MIN = 1440
STOPS = [("swing_+5", "swing", 5), ("swing_+10", "swing", 10)]
TARGETS = [("2R", "r", 2), ("3R", "r", 3), ("liq_session", "col", "liq_session")]
MODELS = ["FVG", "IFVG", "CE", "MSS", "MSS_FVG", "CISD", "SWEEP_DISP", "SWEEP_MSS", "OB", "BREAKER",
          "MITIGATION", "BPR", "OTE", "SMT_MSS", "ICT2022", "SILVER_BULLET", "UNICORN", "TURTLE_SOUP",
          "PO3", "OPENING_RANGE", "REJECTION", "VOLUME_IMB"]
SB_WINDOWS = [(180, 240), (600, 660), (840, 900)]


def _fractal_hi(H):
    out = np.zeros(len(H), bool)
    out[1:-1] = (H[1:-1] > H[:-2]) & (H[1:-1] > H[2:])
    return out


def _fractal_lo(L):
    out = np.zeros(len(L), bool)
    out[1:-1] = (L[1:-1] < L[:-2]) & (L[1:-1] < L[2:])
    return out


def signals_for_slice(O, H, L, C, p0, pend, mod, es=None, day_open=None):
    """All model signals for one setup on one timeframe (bullish frame).

    Arrays cover LTF bars from the lookback start; p0 = bar containing the tap; pend = last bar
    allowed. Returns {model: (signal_bar, kind, price, extra)} with kind 'market' or 'limit'.
    extra may hold 'deadline' (last LTF bar a limit may fill in).
    """
    n = len(O)
    sig = {}
    fhi, flo = _fractal_hi(H), _fractal_lo(L)
    body = np.abs(C - O)

    # bullish / bearish FVGs (k = 3rd candle)
    bull_fvg = [k for k in range(2, n) if L[k] > H[k - 2]]
    bear_fvg = [k for k in range(2, n) if H[k] < L[k - 2]]

    # 1 / 3: first bullish FVG after the tap
    for k in bull_fvg:
        if p0 < k <= pend:
            sig["FVG"] = (k, "limit", L[k], {})
            sig["CE"] = (k, "limit", (L[k] + H[k - 2]) / 2, {})
            break

    # 16 silver bullet
    for k in bull_fvg:
        if p0 < k <= pend:
            for s0, e0 in SB_WINDOWS:
                if s0 <= mod[k] < e0:
                    dl = k
                    while dl + 1 < n and s0 <= mod[dl + 1] < e0:
                        dl += 1
                    sig["SILVER_BULLET"] = (k, "limit", L[k], {"deadline": dl})
                    break
            if "SILVER_BULLET" in sig:
                break

    # walk forward for structure-based models
    low_i = p0
    mss_i = ref_i = mss_low = None
    cisd_i = None
    for j in range(p0 + 1, pend + 1):
        if L[j] < L[low_i]:
            low_i = j          # new low since the tap; a reversal signal needs a later candle
            continue
        # CISD: run of down-close candles ending at/just before the low candle
        if cisd_i is None:
            r = low_i if C[low_i] < O[low_i] else low_i - 1
            if r >= 0 and C[r] < O[r]:
                s = r
                while s - 1 >= 0 and C[s - 1] < O[s - 1]:
                    s -= 1
                if C[j] > O[s]:
                    cisd_i = j
        if mss_i is None:
            cands = np.flatnonzero(fhi[:low_i]) if low_i >= 2 else []
            if len(cands):
                r = int(cands[-1])
                if C[j] > H[r]:
                    mss_i, ref_i, mss_low = j, r, low_i
        if mss_i is not None and cisd_i is not None:
            break
    if cisd_i is not None:
        sig["CISD"] = (cisd_i, "market", None, {})
    if mss_i is not None:
        lo = mss_low
        sig["MSS"] = (mss_i, "market", None, {})
        mfvg = None
        for k in bull_fvg:
            if k - 2 >= lo and k <= mss_i + 2 and k <= pend:
                mfvg = k
                break
        if mfvg is not None:
            sig["MSS_FVG"] = (max(mfvg, mss_i), "limit", L[mfvg], {})
        # OB: last down-close candle at or before the low
        ob = next((i for i in range(lo, -1, -1) if C[i] < O[i]), None)
        if ob is not None and O[ob] > L[lo]:
            sig["OB"] = (mss_i, "limit", O[ob], {})
        # breaker / mitigation
        pls = np.flatnonzero(flo[:ref_i])
        prior_low = L[pls[-1]] if len(pls) else np.inf
        bk = next((i for i in range(ref_i, -1, -1) if C[i] > O[i]), None)
        if bk is not None:
            name = "BREAKER" if L[lo] < prior_low else "MITIGATION"
            sig[name] = (mss_i, "limit", H[bk], {})
            if name == "BREAKER" and mfvg is not None:
                top = min(H[bk], L[mfvg])
                bot = max(L[bk], H[mfvg - 2])
                if top > bot:
                    sig["UNICORN"] = (max(mfvg, mss_i), "limit", top, {})
        # OTE: dynamic 70.5% retracement after the MSS
        hh = H[lo:mss_i + 1].max()
        for j in range(mss_i + 1, pend + 1):
            lvl = hh - 0.705 * (hh - L[lo])
            if L[j] <= lvl:
                sig["OTE"] = (j - 1, "limit", lvl, {"deadline": j})   # fills on bar j at most
                break
            hh = max(hh, H[j])
        # ICT 2022: the low swept an earlier swing low
        swept = [k for k in np.flatnonzero(flo[:lo]) if k + 1 < lo and L[lo] < L[k] and L[k + 1:lo].min() >= L[k]]
        if swept and mfvg is not None:
            sig["ICT2022"] = (max(mfvg, mss_i), "limit", L[mfvg], {})

    # sweeps of untaken confirmed swing lows
    sweep_j, sweep_lvl = None, None
    for k in np.flatnonzero(flo):
        if k + 2 > pend:
            break
        after = np.flatnonzero(L[k + 2:pend + 1] < L[k])
        if not len(after):
            continue
        j = k + 2 + int(after[0])
        if j < p0:
            continue
        if sweep_j is None or j < sweep_j:
            sweep_j, sweep_lvl = j, L[k]
    if sweep_j is not None:
        for j in range(sweep_j, min(sweep_j + 2, pend + 1)):
            if C[j] > sweep_lvl:
                sig["TURTLE_SOUP"] = (j, "market", None, {})
                break
        for j in range(sweep_j, min(sweep_j + 4, pend + 1)):
            med = np.median(body[max(0, j - 20):j]) if j > 0 else np.inf
            if C[j] > O[j] and body[j] >= 2 * med and C[j] > sweep_lvl:
                sig["SWEEP_DISP"] = (j, "market", None, {})
                break
        if mss_i is not None and mss_i > sweep_j:
            sig["SWEEP_MSS"] = (mss_i, "market", None, {})

    # 12 BPR
    for k in bull_fvg:
        if not (p0 < k <= pend):
            continue
        for b in reversed(bear_fvg):
            if b >= k:
                continue
            top = min(L[k], L[b - 2])
            bot = max(H[k - 2], H[b])
            if top > bot:
                sig["BPR"] = (k, "limit", top, {})
                break
        if "BPR" in sig:
            break

    # 22 rejection block
    run_low = np.inf
    for j in range(p0, pend + 1):
        run_low = min(run_low, L[j])
        rng = H[j] - L[j]
        wick = min(O[j], C[j]) - L[j]
        if j > p0 and L[j] == run_low and rng > 0 and wick >= 2 * body[j] and wick >= 0.5 * rng:
            sig["REJECTION"] = (j, "limit", min(O[j], C[j]), {})
            break

    # 24 volume imbalance
    for j in range(p0 + 1, pend + 1):
        if C[j - 1] > O[j - 1] and C[j] > O[j] and O[j] > C[j - 1]:
            sig["VOLUME_IMB"] = (j, "limit", O[j], {})
            break

    # 19 PO3 (day_open in bullish frame)
    if day_open is not None:
        below = False
        for j in range(p0, pend + 1):
            if mod[j] == 18 * 60 and j > p0:
                break                      # next trading day started
            if L[j] < day_open:
                below = True
            if below and C[j] > day_open:
                sig["PO3"] = (j, "market", None, {})
                break

    # 21 opening range
    j = p0
    while j <= pend:
        if mod[j] >= 570 and mod[j] < 600:
            s = j
            while s - 1 >= 0 and 570 <= mod[s - 1] < 600:
                s -= 1                      # whole opening range, even if the tap was inside it
            while j <= pend and 570 <= mod[j] < 600:
                j += 1
            if j > pend:
                break
            orh = H[s:j].max()
            while j <= pend and 600 <= mod[j] < 960:
                if C[j] > orh:
                    sig["OPENING_RANGE"] = (j, "market", None, {})
                    break
                j += 1
            break
        j += 1

    # 14 SMT (es = dict with ES L in bullish frame aligned to these bars, NaN where missing)
    if es is not None and p0 > 0 and mss_i is not None:
        nq_ref = L[:p0].min()
        es_ref = np.nanmin(es[:p0]) if np.isfinite(es[:p0]).any() else np.nan
        if np.isfinite(es_ref):
            smt = None
            nq_run = np.minimum.accumulate(L[p0:pend + 1])
            es_run = np.fmin.accumulate(np.where(np.isfinite(es[p0:pend + 1]), es[p0:pend + 1], np.inf))
            for i in range(len(nq_run)):
                nq_ll, es_ll = nq_run[i] < nq_ref, es_run[i] < es_ref
                if nq_ll != es_ll:
                    smt = p0 + i
                    break
                if nq_ll and es_ll:
                    break
            if smt is not None and mss_i > smt:
                sig["SMT_MSS"] = (mss_i, "market", None, {})
    return sig


def build_model_fills(adj, daily, touches, es_adj):
    o, h, l = adj["open"].to_numpy(), adj["high"].to_numpy(), adj["low"].to_numpy()
    t_ns = adj.index.asi8
    n = len(adj)
    ny = adj.index.tz_convert(NY)
    mod1 = np.asarray(ny.hour * 60 + ny.minute)
    day_first_i, day_last_i = daily["first_i"].to_numpy(), daily["last_i"].to_numpy()
    dopen = daily["open"].to_numpy()
    atr = st.daily_atr(daily)
    day_pos = {d.date(): i for i, d in enumerate(daily.index)}
    bars = {m: ltf_bars(adj, m) for m in TFS}
    es_bars = {}
    for m in TFS:
        eb = ltf_bars(es_adj, m)
        keys = es_adj.index.asi8[eb["first"]] // (m * 60_000_000_000)
        es_bars[m] = (keys, eb)
    fills, status = [], []
    for r in touches[touches.touched].itertuples(index=False):
        t0 = int(adj.index.searchsorted(pd.Timestamp(r.touch_time_utc)))
        sgn = 1 if r.direction == "bullish" else -1
        Lm, Om = (l, o) if sgn == 1 else (-h, -o)
        far = r.bottom if sgn == 1 else -r.top
        td_k = int(np.searchsorted(day_first_i, t0, side="right") - 1)
        cap = day_last_i[min(td_k + st.CAP_DAYS - 1, len(day_last_i) - 1)] + 1
        dclose = daily["close"].to_numpy()[td_k:] * sgn
        inv = dclose < far
        inv_bar = day_last_i[td_k + int(np.argmax(inv))] if inv.any() else n - 1
        wend = min(int(np.searchsorted(t_ns, t_ns[t0] + WAIT_MIN * 60_000_000_000)) - 1, inv_bar, n - 1)
        lb_start = int(np.searchsorted(t_ns, t_ns[t0] - LOOKBACK_MIN * 60_000_000_000))
        base = {"fvg_id": r.fvg_id, "direction": r.direction, "sgn": sgn, "touch_session": r.touch_session,
                "cap": cap, "far": far, "atr": atr[day_pos[pd.Timestamp(r.formation_date).date()]], "size_pts": r.size_pts,
                "tap_bar": t0}
        for m in TFS:
            B = bars[m]
            first, last = B["first"], B["last"]
            a = int(np.searchsorted(last, lb_start, side="left"))
            b = int(np.searchsorted(first, wend, side="right"))
            if b - a < 5:
                continue
            if sgn == 1:
                O, H, L, C = B["o"][a:b], B["h"][a:b], B["l"][a:b], B["c"][a:b]
            else:
                O, H, L, C = -B["o"][a:b], -B["l"][a:b], -B["h"][a:b], -B["c"][a:b]
            fst, lst = first[a:b], last[a:b]
            p0 = int(np.searchsorted(lst, t0, side="left"))
            pend = int(np.searchsorted(lst, wend, side="right")) - 1
            if p0 >= pend:
                continue
            mod = mod1[fst]
            # ES aligned by bar key
            keys_nq = t_ns[fst] // (m * 60_000_000_000)
            ek, eb = es_bars[m]
            pos = np.searchsorted(ek, keys_nq)
            pos = np.clip(pos, 0, len(ek) - 1)
            ok = ek[pos] == keys_nq
            es_l = np.where(ok, eb["l"][pos] if sgn == 1 else -eb["h"][pos], np.nan)
            sig = signals_for_slice(O, H, L, C, p0, pend, mod, es=es_l, day_open=dopen[td_k] * sgn)
            # IFVG (Test 2 model B), reusing the Test 2 detector on the full LTF arrays
            res = find_inversion(B, sgn, t0, wend, lb_start)
            if res is not None:
                cb, top, bot = res
                sig["IFVG"] = (int(np.searchsorted(lst, cb)), "limit", top, {})
            for name in MODELS:
                key = f"{name}_{m}m"
                if name not in sig:
                    status.append({"fvg_id": r.fvg_id, "model": key, "traded": False, "reason": "no_signal"})
                    continue
                sb, kind, price, extra = sig[name]
                sclose = int(lst[sb])                   # 1m index where the signal candle closes
                if sclose < t0 or sclose >= wend:
                    status.append({"fvg_id": r.fvg_id, "model": key, "traded": False, "reason": "no_signal"})
                    continue
                stop_lvl = float(Lm[t0:sclose + 1].min())
                deadline = int(lst[extra["deadline"]]) if "deadline" in extra else wend
                if kind == "market":
                    f = sclose + 1
                    px = Om[f] + st.TICK
                    if f >= cap or px <= stop_lvl:
                        status.append({"fvg_id": r.fvg_id, "model": key, "traded": False, "reason": "invalid", "signal_bar": sclose})
                        continue
                else:
                    if price <= stop_lvl:
                        status.append({"fvg_id": r.fvg_id, "model": key, "traded": False, "reason": "invalid", "signal_bar": sclose})
                        continue
                    s0 = sclose + 1
                    seg = Lm[s0:deadline + 1]
                    hit = np.flatnonzero(seg <= price - st.TICK)
                    stp = np.flatnonzero(seg < stop_lvl)
                    if not len(hit) or (len(stp) and stp[0] < hit[0]):
                        status.append({"fvg_id": r.fvg_id, "model": key, "traded": False, "reason": "no_fill", "signal_bar": sclose})
                        continue
                    f = s0 + int(hit[0])
                    px = min(price, Om[f])
                status.append({"fvg_id": r.fvg_id, "model": key, "traded": True, "reason": "filled",
                               "signal_bar": sclose})
                fills.append({**base, "level": key, "model": name, "tf": m, "fill_bar": f, "entry": px,
                              "swing": stop_lvl, "signal_bar": sclose, "minutes_tap_to_entry": (t_ns[f] - t_ns[t0]) / 60e9,
                              "entry_minute_ny": int(mod1[f])})
    return pd.DataFrame(fills), pd.DataFrame(status)


COLS = ["entry", "stop", "target", "trades", "trades_per_month", "win_rate_pct", "avg_R", "median_stop_pts",
        "expectancy_usd", "profit_factor", "total_usd", "max_account_drawdown_usd", "max_losing_streak",
        "train_expectancy_usd", "test_expectancy_usd", "years_profitable"]


def run(data_dir="data/raw/NQ.v.0_ohlcv-1m", es_dir="data/raw/ES.v.0_ohlcv-1m",
        out_dir="results/nq_daily_fvg/test3_ict_models") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "MODEL_DEFINITIONS.md").write_text("# Test 3 model definitions\n\n```\n" + __doc__ + "\n```\n", encoding="utf-8")
    raw = load_bars(data_dir)
    adj, offset = back_adjust(raw)
    es_adj, _ = back_adjust(load_bars(es_dir))
    daily = build_daily(adj)
    fvgs = detect_daily_fvgs(daily)
    touches = first_touch(raw, adj, offset, daily, fvgs)
    touches.insert(0, "fvg_id", np.arange(1, len(touches) + 1))
    setups = int(touches.touched.sum())
    fills, status = build_model_fills(adj, daily, touches, es_adj)
    fills = add_liquidity(fills, adj, daily, fvgs)
    fills.to_csv(out_dir / "entries.csv", index=False)
    status.to_csv(out_dir / "signal_status_per_setup.csv", index=False)
    trades = st.simulate(adj, raw, fills, stops=STOPS, targets=TARGETS)
    trades = trades.merge(fills[["fvg_id", "level", "minutes_tap_to_entry", "entry_minute_ny"]]
                          .rename(columns={"level": "entry"}), on=["fvg_id", "entry"])
    trades.to_parquet(out_dir / "all_trades.parquet", index=False)
    months = (adj.index[-1] - adj.index[0]).days / 30.44
    grid = st.summarize(trades, setups, months, 0, 0)
    R = trades.assign(R=trades.pnl_pts / trades.stop_dist_pts).groupby(["entry", "stop", "target"]) \
        .agg(avg_R=("R", "mean"), median_stop_pts=("stop_dist_pts", "median")).round(3).reset_index()
    grid = grid.merge(R, on=["entry", "stop", "target"])
    grid["model"] = grid.entry.str.rsplit("_", n=1).str[0]
    grid["tf"] = grid.entry.str.rsplit("_", n=1).str[1]
    grid.to_csv(out_dir / "all_combinations.csv", index=False)

    main = grid[(grid.stop == "swing_+10") & (grid.target == "liq_session")]
    ranking = main.sort_values("avg_R", ascending=False)[["model", "tf"] + COLS]
    best_tf = main.loc[main.groupby("model").avg_R.idxmax()].sort_values("avg_R", ascending=False)[["model", "tf"] + COLS]
    ok = grid[(grid.train_trades >= 40) & (grid.test_trades >= 15)]
    robust = ok[ok.all_years_profitable & (ok.test_expectancy_usd > 0)].sort_values("avg_R", ascending=False)[["model", "tf"] + COLS]
    taken = status.groupby("model").agg(trades=("traded", "sum")).reset_index()
    taken["setups"] = setups
    taken["taken_pct"] = (100 * taken.trades / setups).round(1)
    tables = {"ranking_swing10_session_target": ranking, "best_timeframe_per_model": best_tf,
              "robust_every_year_profitable": robust.head(40), "trades_per_model": taken}
    with open(out_dir / "summary.md", "w", encoding="utf-8") as f:
        f.write("# NQ daily FVG, Test 3: ICT entry models\n\n")
        f.write(f"{setups} setups, {len(grid):,} combinations, {len(trades):,} simulated trades. "
                "Benchmark = IFVG_5m. Costs: $2.50/side commission (PLACEHOLDER), 1 tick stop slippage, "
                "limits 1 tick through, stop first if both hit in one minute. avg_R = average result per trade "
                "in units of what you risked. Train = before 2025, Test = 2025-26.\n\n")
        f.write("Exact definitions: see MODEL_DEFINITIONS.md.\n\n")
        for name, t in tables.items():
            t.to_csv(out_dir / f"{name}.csv", index=False)
            f.write(f"## {name}\n\n{_md(t)}\n\n")
    return {"grid": grid, "trades": trades, "fills": fills, "tables": tables, "touches": touches}


if __name__ == "__main__":
    res = run()
    pd.set_option("display.width", 330)
    pd.set_option("display.max_columns", 40)
    for k, v in res["tables"].items():
        print(f"\n== {k} ==")
        print(v.head(50).to_string(index=False))
