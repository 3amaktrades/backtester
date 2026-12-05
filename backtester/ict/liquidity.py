"""Liquidity levels (old highs/lows) and sweeps of them."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from backtester.ict.base import Bar


@dataclass
class Level:
    price: float
    kind: str              # "high" = buy-side liquidity above, "low" = sell-side liquidity below
    source: str = ""       # e.g. "swing", "asia", "pdh"
    time: Optional[pd.Timestamp] = None
    status: str = "active"  # active | pending | swept | broken
    _deadline: int = -1
    _extreme: float = 0.0


@dataclass
class Sweep:
    level: Level
    direction: str         # "bearish" (swept a high, closed back below) or "bullish" (swept a low)
    index: int             # bar where the sweep was confirmed (= known_at)
    time: pd.Timestamp
    extreme: float         # furthest price reached beyond the level

    @property
    def known_at(self) -> int:
        return self.index


class SweepDetector:
    """A sweep = price trades beyond a level, then closes back inside.

    reclaim_bars=0: the same bar must close back inside (a wick through).
    reclaim_bars=n: a close back inside within n bars after the first break
    still counts. Otherwise the level is marked "broken" (real breakout).
    """

    def __init__(self, reclaim_bars: int = 0):
        self.reclaim_bars = reclaim_bars
        self.levels: list[Level] = []

    def add_level(self, price: float, kind: str, source: str = "", time=None) -> Level:
        lv = Level(price, kind, source, time)
        self.levels.append(lv)
        return lv

    @property
    def active_levels(self) -> list[Level]:
        return [lv for lv in self.levels if lv.status in ("active", "pending")]

    def clear(self) -> None:
        self.levels = []

    def update(self, bar: Bar) -> list[Sweep]:
        out = []
        for lv in self.levels:
            if lv.status not in ("active", "pending"):
                continue
            above = lv.kind == "high"
            beyond = bar.high > lv.price if above else bar.low < lv.price
            back_inside = bar.close < lv.price if above else bar.close > lv.price
            if lv.status == "active":
                if not beyond:
                    continue
                lv._extreme = bar.high if above else bar.low
                if back_inside:
                    lv.status = "swept"
                    out.append(Sweep(lv, "bearish" if above else "bullish", bar.index, bar.time, lv._extreme))
                elif self.reclaim_bars > 0:
                    lv.status, lv._deadline = "pending", bar.index + self.reclaim_bars
                else:
                    lv.status = "broken"
            else:  # pending: closed beyond earlier, waiting for a reclaim
                lv._extreme = max(lv._extreme, bar.high) if above else min(lv._extreme, bar.low)
                if back_inside:
                    lv.status = "swept"
                    out.append(Sweep(lv, "bearish" if above else "bullish", bar.index, bar.time, lv._extreme))
                elif bar.index >= lv._deadline:
                    lv.status = "broken"
        if len(self.levels) > 1000:
            self.levels = [lv for lv in self.levels if lv.status in ("active", "pending")]
        return out
