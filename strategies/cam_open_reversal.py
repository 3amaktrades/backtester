"""NY-open reversal on NQ, confirmed by ES. Rules: docs/CAM_OPEN_REVERSAL_SPEC.md.

Run (from the repo root):  python -m strategies.run_cam_test

Everything is written for a LONG. Shorts use the same code on mirrored prices
(price * -1, highs and lows swapped). on_bar only ever slices data that has
already closed, for NQ (ctx.bars) and for ES (cut at the same time).
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from backtester import Strategy, sessions
from backtester.data.store import load_bars

OPEN_MIN, LAST_SIGNAL_MIN = 9 * 60 + 30, 11 * 60
FOMC = {date.fromisoformat(d) for d in """
2021-12-15 2022-01-26 2022-03-16 2022-05-04 2022-06-15 2022-07-27 2022-09-21 2022-11-02 2022-12-14
2023-02-01 2023-03-22 2023-05-03 2023-06-14 2023-07-26 2023-09-20 2023-11-01 2023-12-13
2024-01-31 2024-03-20 2024-05-01 2024-06-12 2024-07-31 2024-09-18 2024-11-07 2024-12-18
2025-01-29 2025-03-19 2025-05-07 2025-06-18 2025-07-30 2025-09-17 2025-10-29 2025-12-10
2026-01-28 2026-03-18 2026-04-29 2026-06-17 2026-07-29 2026-09-16 2026-10-28 2026-12-09""".split()}


def mirror(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"open": -df["open"], "high": -df["low"], "low": -df["high"], "close": -df["close"]},
                        index=df.index)


def resample(df: pd.DataFrame, rule: str, now: pd.Timestamp) -> pd.DataFrame:
    """Higher-timeframe candles in New York time, only those fully closed by `now`.
    4h candles start at 18, 22, 02, 06, 10, 14."""
    ny = df.set_axis(sessions.to_ny(df.index))
    off = "2h" if rule == "4h" else None
    out = ny.resample(rule, offset=off).agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return out[out.index + pd.Timedelta(rule) <= sessions.to_ny(now)]


def gaps(h: np.ndarray, l: np.ndarray, bull: bool):
    """(third-bar index, bottom, top) for every fair value gap."""
    idx = np.flatnonzero(l[2:] > h[:-2]) + 2 if bull else np.flatnonzero(h[2:] < l[:-2]) + 2
    return [(i, h[i - 2], l[i]) if bull else (i, h[i], l[i - 2]) for i in idx]


def swings(x: np.ndarray, low: bool, n: int = 2) -> list[int]:
    """Swing points, known only after n later bars have closed."""
    out = []
    for i in range(n, len(x) - n):
        w = x[i - n:i + n + 1]
        if x[i] == (w.min() if low else w.max()):
            out.append(i)
    return out


def untouched_equal_highs(h: np.ndarray, tol: float) -> list[float]:
    pts, out = swings(h, low=False), []
    for a, i in enumerate(pts):
        for j in pts[a + 1:]:
            level = max(h[i], h[j])
            if abs(h[i] - h[j]) <= tol and h[j + 1:].max(initial=-np.inf) < level and h[i + 1:j].max(initial=-np.inf) <= level:
                out.append(level)
    return out


def day_levels(hist: pd.DataFrame, now: pd.Timestamp, p) -> dict | None:
    """Levels known at 9:30. `hist` = closed 1m bars before 9:30, in one price frame."""
    td = sessions.trading_day(hist.index)
    ny = sessions.to_ny(hist.index)
    mins = np.asarray(ny.hour * 60 + ny.minute)
    today = sessions.trading_day(pd.DatetimeIndex([now]))[0]
    cur = np.asarray(td == today)
    prev_days = td[~cur]
    if not cur.any() or not len(prev_days):
        return None
    h, l = hist["high"].to_numpy(), hist["low"].to_numpy()
    lows, highs = [], []   # untouched marked levels

    def add(mask: np.ndarray):
        if not mask.any():
            return
        end = np.flatnonzero(mask)[-1] + 1
        hi, lo = h[mask].max(), l[mask].min()
        if h[end:].max(initial=-np.inf) < hi:
            highs.append(hi)
        if l[end:].min(initial=np.inf) > lo:
            lows.append(lo)

    add(np.asarray(td == prev_days[-1]))                          # previous day
    add(cur & (mins >= 18 * 60))                                  # Asia 18:00-00:00
    add(cur & (mins >= 2 * 60) & (mins < 5 * 60))                 # London 02:00-05:00

    keep = np.asarray(td >= prev_days.unique()[-p.lookback_days:][0])
    recent = hist[keep]
    tol = p.equal_tol_pct / 100 * abs(recent["close"].iloc[-1])
    m15 = resample(recent, "15min", now)
    highs += untouched_equal_highs(m15["high"].to_numpy(), tol)
    lows += [-x for x in untouched_equal_highs(-m15["low"].to_numpy(), tol)]

    bull_gaps, bear_gaps = [], []
    r_ny = sessions.to_ny(recent.index)
    r_hi, r_lo = recent["high"].to_numpy(), recent["low"].to_numpy()
    for rule in ("15min", "1h", "4h"):
        c = resample(recent, rule, now)
        ch, cl = c["high"].to_numpy(), c["low"].to_numpy()

        def after(i: int) -> int:    # first 1m bar after candle i closed, up to 9:30
            return int(r_ny.searchsorted(c.index[i] + pd.Timedelta(rule)))

        for i, bot, top in gaps(ch, cl, bull=True):                 # unfilled gaps below
            if r_lo[after(i):].min(initial=np.inf) > top:
                bull_gaps.append((bot, top))
        for i, bot, top in gaps(ch, cl, bull=False):                # unfilled gaps above
            if r_hi[after(i):].max(initial=-np.inf) < bot:
                bear_gaps.append((bot, top))

    # draw stand-in: the latest 1h gap event (a gap forming, or a gap closed through)
    c = resample(recent, "1h", now)
    ch, cl, cc = c["high"].to_numpy(), c["low"].to_numpy(), c["close"].to_numpy()
    events = []
    for bull in (True, False):
        for i, bot, top in gaps(ch, cl, bull):
            events.append((i, 1 if bull else -1))
            through = np.flatnonzero(cc[i + 1:] < bot) if bull else np.flatnonzero(cc[i + 1:] > top)
            if len(through):
                events.append((i + 1 + through[0], -1 if bull else 1))
    bias = max(events)[1] if events else 0

    pmask = np.asarray(td == prev_days[-1])
    prev_up = hist["close"].to_numpy()[pmask][-1] > hist["open"].to_numpy()[pmask][0]
    eq_highs = untouched_equal_highs(m15["high"].to_numpy(), tol)

    midnight = hist["open"].to_numpy()[cur & (mins < 18 * 60)]
    at830 = hist["open"].to_numpy()[cur & (mins >= 8 * 60 + 30) & (mins < 18 * 60)]
    if not len(midnight) or not len(at830):
        return None
    return {"lows": lows, "highs": highs, "bull_gaps": bull_gaps, "bear_gaps": bear_gaps,
            "bias": bias, "midnight": midnight[0], "o830": at830[0],
            "prev_up": prev_up, "eq_highs": eq_highs, "last": hist["close"].to_numpy()[-1]}


def draw_above(lv: dict) -> float | None:
    """The draw: nearest untouched marked high or unfilled bearish gap above the 9:30 price."""
    ups = [x for x in lv["highs"] if x > lv["last"]] + [bot for bot, _ in lv["bear_gaps"] if bot > lv["last"]]
    return min(ups) if ups else None


def hit_something(low_since_open: float, lv: dict) -> bool:
    """Did price take a marked low or tap an unfilled bullish gap?"""
    return any(low_since_open < x for x in lv["lows"]) or any(low_since_open <= top for _, top in lv["bull_gaps"])


class CamOpenReversal(Strategy):
    name = "cam_open_reversal"
    params = {
        "es_bars": "data/bars/ES_1m_adj.parquet",
        "draw_rule": "h1_gap",       # "h1_gap", "prev_day", "nearest" or "off"
        "nearest_ratio": 1.25,       # "nearest": if the far draw is less than this many times the near one, no trade
        "target_set": "plan",        # "plan": equal highs, high since 9:30, unfilled gaps. "all": any marked high
        "need_es": True,
        "need_below_opens": True,
        "buildup": "either",         # "either": swept cluster of lows OR a second sweep; "cluster": only a swept cluster; "off"
        "min_r": 1.0,
        "max_r": 2.0,
        "max_tries": 2,
        "equal_tol_pct": 0.02,       # how close two highs/lows must be to be "equal"
        "lookback_days": 5,
        "stop_gap_tol": 0.25,        # "just below your stop" = within this share of the risk
        "skip_fomc": True,
        "skip_opex": True,
    }

    def on_start(self, ctx):
        self.es = load_bars(self.p.es_bars)
        self.day = None

    # ------------------------------------------------------------ per day
    def _new_day(self, ctx, d):
        ny = ctx.ny_time
        open_ts = ny.normalize() + pd.Timedelta(minutes=OPEN_MIN)
        open_utc = open_ts.tz_convert("UTC")
        self.day, self.sides, self.tries, self.last_low = d, {}, 0, {}
        opex = d.weekday() == 4 and 15 <= d.day <= 21
        if (self.p.skip_fomc and d in FOMC) or (self.p.skip_opex and opex):
            return
        n = len(ctx.bars)
        nq = ctx.bars.df(last=12000)
        nq = nq[nq.index < open_utc]
        es_end = self.es.index.searchsorted(open_utc)
        es = self.es.iloc[max(0, es_end - 12000):es_end]
        if len(nq) < 3000 or len(es) < 3000 or n < 3000:
            return
        cand = {}
        for side in (1, -1):
            a, b = (nq, es) if side == 1 else (mirror(nq), mirror(es))
            lv, elv = day_levels(a, open_utc, self.p), day_levels(b, open_utc, self.p)
            if lv is None or elv is None:
                continue
            draw = draw_above(lv)                    # can't name the draw -> no trade this side
            if draw is None:
                continue
            rule = self.p.draw_rule                  # mirrored frame: "up" means down for shorts
            if rule == "h1_gap" and lv["bias"] != 1:
                continue
            if rule == "prev_day" and not lv["prev_up"]:
                continue
            cand[side] = (lv, elv, open_utc, draw)
        if self.p.draw_rule == "nearest" and len(cand) == 2:
            d1 = cand[1][3] - cand[1][0]["last"]
            d2 = cand[-1][3] - cand[-1][0]["last"]
            if max(d1, d2) < self.p.nearest_ratio * min(d1, d2):
                cand = {}                            # both sides look equal -> no trade today
            else:
                cand = {1: cand[1]} if d1 < d2 else {-1: cand[-1]}
        self.sides = cand

    # ------------------------------------------------------------ per bar
    def on_bar(self, ctx):
        ny = ctx.ny_time
        close_min = ny.hour * 60 + ny.minute + 1
        if not (OPEN_MIN < close_min <= LAST_SIGNAL_MIN):
            return
        d = ny.date()
        if d != self.day:
            self._new_day(ctx, d)
        if not ctx.is_flat or ctx.pending_orders or self.tries >= self.p.max_tries:
            return
        for side in list(self.sides):
            if self._try(ctx, side):
                return

    def _try(self, ctx, side) -> bool:
        lv, elv, open_utc, draw = self.sides[side]
        raw = ctx.bars.df(last=200)
        df = raw if side == 1 else mirror(raw)
        o_i = int(df.index.searchsorted(open_utc))
        h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        if o_i >= len(df):
            return False
        if self.p.draw_rule != "off" and h[o_i:].max() >= draw:
            del self.sides[side]                     # draw already reached before entry
            return False
        low_i = o_i + int(np.argmin(l[o_i:]))
        low = l[low_i]
        if low_i == len(df) - 1 or low >= self.last_low.get(side, np.inf):
            return False                              # no close after the low, or no new sweep
        if not hit_something(low, lv):
            return False
        if self.p.need_below_opens and not (low < lv["midnight"] and low < lv["o830"]):
            return False
        if self.p.need_es:
            a = self.es.index.searchsorted(open_utc)
            b = self.es.index.searchsorted(ctx.time, side="right")   # bars closed by now
            es = self.es.iloc[a:b]
            if es.empty:
                return False
            es_low = es["low"].min() if side == 1 else -es["high"].max()
            if not hit_something(es_low, elv):
                return False

        # trigger: this bar is the first close above the last bearish 1m gap of the drop
        start = max(0, low_i - 30)
        drop = [(i + start, bot, top) for i, bot, top in gaps(h[start:low_i + 1], l[start:low_i + 1], bull=False)]
        if not drop:
            return False
        gi, _, top = drop[-1]
        if not (c[-1] > top and (c[low_i:-1] <= top).all()):
            return False

        if self.p.buildup != "off" and not self._buildup(l, o_i, low_i, c[-1]):
            return False

        tick = ctx.ticks(1)
        entry, stop = c[-1], low - tick
        risk = entry - stop
        # targets: marked highs, today's high since 9:30, unfilled gaps above
        today_high = h[o_i:].max()
        high_since = h[o_i:].max()
        tops = lv["eq_highs"] if self.p.target_set == "plan" else lv["highs"]
        cands = [x for x in tops if x > entry and high_since < x]
        cands += [bot for bot, _ in lv["bear_gaps"] if bot > entry and high_since < bot]
        if today_high > entry:
            cands.append(today_high)
        if not cands:
            return False
        dist = min(cands) - entry
        if dist < self.p.min_r * risk:
            return False
        target = entry + min(dist, self.p.max_r * risk)

        # no new 5m / 15m bearish gap sitting at or just below the stop
        for rule in ("5min", "15min"):
            k = resample(df, rule, ctx.close_time)
            k = k[k.index >= sessions.to_ny(open_utc)]
            for _, bot, gtop in gaps(k["high"].to_numpy(), k["low"].to_numpy(), bull=False):
                if bot <= stop and gtop >= stop - self.p.stop_gap_tol * risk:
                    return False

        self.tries += 1
        self.last_low[side] = low
        if side == 1:
            ctx.buy(stop_loss=stop, take_profit=target, tag="cam_long", good_for_bars=1)
        else:
            ctx.sell(stop_loss=-stop, take_profit=-target, tag="cam_short", good_for_bars=1)
        return True

    def _buildup(self, l, o_i, low_i, close) -> bool:
        """Either the sweep took out two lows that sat close together (build-up),
        or there was a first dip and then a second, deeper sweep."""
        start = max(0, o_i - 60)
        pre = l[start:low_i]
        pts = [pre[i] for i in swings(pre, low=True) if pre[i] > l[low_i]]
        tol = self.p.equal_tol_pct / 100 * abs(close)
        cluster = any(abs(a - b) <= tol for i, a in enumerate(pts) for b in pts[i + 1:])
        first_dips = [i for i in swings(l[o_i:low_i], low=True) if l[o_i + i] > l[low_i]]
        return cluster if self.p.buildup == "cluster" else (cluster or bool(first_dips))
