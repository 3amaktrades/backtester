"""Swing highs and lows (fractals)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from backtester.ict.base import Bar


@dataclass
class Swing:
    kind: str            # "high" or "low"
    price: float
    index: int           # bar that made the high/low
    time: pd.Timestamp
    known_at: int        # first bar index where it may be used (= index + right)


class SwingDetector:
    """Bar i is a swing high if its high is above the highs of the `left` bars
    before it and the `right` bars after it (strictly; ties are not swings).
    It is only KNOWN once the `right`-th bar after it has closed."""

    def __init__(self, left: int = 2, right: Optional[int] = None):
        self.left = left
        self.right = left if right is None else right
        self._buf: deque[Bar] = deque(maxlen=self.left + self.right + 1)
        self.highs: list[Swing] = []
        self.lows: list[Swing] = []

    @property
    def last_high(self) -> Optional[Swing]:
        return self.highs[-1] if self.highs else None

    @property
    def last_low(self) -> Optional[Swing]:
        return self.lows[-1] if self.lows else None

    def update(self, bar: Bar) -> list[Swing]:
        self._buf.append(bar)
        if len(self._buf) < self._buf.maxlen:
            return []
        bars = list(self._buf)
        mid = bars[self.left]
        others = bars[: self.left] + bars[self.left + 1:]
        out = []
        if all(mid.high > b.high for b in others):
            s = Swing("high", mid.high, mid.index, mid.time, bar.index)
            self.highs.append(s)
            out.append(s)
        if all(mid.low < b.low for b in others):
            s = Swing("low", mid.low, mid.index, mid.time, bar.index)
            self.lows.append(s)
            out.append(s)
        return out
