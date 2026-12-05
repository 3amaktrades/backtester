"""Fair value gaps (3-candle imbalances) and how they get filled."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from backtester.ict.base import Bar


@dataclass
class FVG:
    direction: str        # "bull" or "bear"
    top: float
    bottom: float
    index: int            # candle 3 (the bar that completes the gap) = known_at
    time: pd.Timestamp    # open time of candle 3
    middle_index: int     # candle 2 (the displacement candle)
    partial_at: Optional[int] = None   # first bar that traded into the gap
    ce_at: Optional[int] = None        # first bar that reached the 50% line (consequent encroachment)
    full_at: Optional[int] = None      # first bar that went through the far edge

    @property
    def known_at(self) -> int:
        return self.index

    @property
    def size(self) -> float:
        return self.top - self.bottom

    @property
    def ce(self) -> float:
        """Consequent encroachment: the gap's 50% level."""
        return (self.top + self.bottom) / 2

    @property
    def is_open(self) -> bool:
        return self.full_at is None

    @property
    def untouched(self) -> bool:
        return self.partial_at is None

    def contains(self, price: float) -> bool:
        return self.bottom <= price <= self.top


class FVGDetector:
    """Bullish FVG: candle 3's low is above candle 1's high; gap = [high1, low3].
    Bearish FVG: candle 3's high is below candle 1's low; gap = [high3, low1].

    min_size: smallest gap (in points) to count.
    full_fill: "wick" (any trade through the far edge) or "close" (a close beyond it).
    max_tracked: stop tracking fills for gaps older than this many gaps.
    """

    def __init__(self, min_size: float = 0.0, full_fill: str = "wick", max_tracked: int = 500):
        self.min_size = min_size
        self.full_fill = full_fill
        self._last3: deque[Bar] = deque(maxlen=3)
        self.gaps: deque[FVG] = deque(maxlen=max_tracked)

    @property
    def open_gaps(self) -> list[FVG]:
        return [g for g in self.gaps if g.is_open]

    def latest(self, direction: Optional[str] = None, open_only: bool = True) -> Optional[FVG]:
        for g in reversed(self.gaps):
            if (direction is None or g.direction == direction) and (g.is_open or not open_only):
                return g
        return None

    def _update_fills(self, bar: Bar) -> None:
        for g in self.gaps:
            if g.full_at is not None:
                continue
            if g.direction == "bull":   # price comes back DOWN into a bullish gap
                if g.partial_at is None and bar.low <= g.top:
                    g.partial_at = bar.index
                if g.ce_at is None and bar.low <= g.ce:
                    g.ce_at = bar.index
                if (bar.low < g.bottom) if self.full_fill == "wick" else (bar.close < g.bottom):
                    g.full_at = bar.index
            else:                        # price comes back UP into a bearish gap
                if g.partial_at is None and bar.high >= g.bottom:
                    g.partial_at = bar.index
                if g.ce_at is None and bar.high >= g.ce:
                    g.ce_at = bar.index
                if (bar.high > g.top) if self.full_fill == "wick" else (bar.close > g.top):
                    g.full_at = bar.index

    def update(self, bar: Bar) -> list[FVG]:
        self._update_fills(bar)          # existing gaps first; a new gap is never "filled" by its own candle
        self._last3.append(bar)
        if len(self._last3) < 3:
            return []
        c1, c2, c3 = self._last3
        out = []
        if c3.low > c1.high and c3.low - c1.high >= self.min_size:
            out.append(FVG("bull", top=c3.low, bottom=c1.high, index=c3.index, time=c3.time, middle_index=c2.index))
        elif c3.high < c1.low and c1.low - c3.high >= self.min_size:
            out.append(FVG("bear", top=c1.low, bottom=c3.high, index=c3.index, time=c3.time, middle_index=c2.index))
        self.gaps.extend(out)
        return out
