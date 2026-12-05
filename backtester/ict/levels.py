"""Session ranges (Asia, London, ...), previous day high/low, midnight open,
plus premium/discount and OTE math."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from backtester import sessions
from backtester.ict.base import Bar


@dataclass
class SessionRange:
    name: str
    high: float
    low: float
    start_time: pd.Timestamp
    known_at: int          # first bar AFTER the session ended

    @property
    def mid(self) -> float:
        return (self.high + self.low) / 2


class SessionRangeTracker:
    """High/low of a time window (e.g. 'asia'). The range is only final (and
    returned) on the first bar after the window ends."""

    def __init__(self, window: "str | sessions.TimeWindow"):
        self.window = sessions.KILLZONES[window] if isinstance(window, str) else window
        self._hi = self._lo = None
        self._start = None
        self.ranges: list[SessionRange] = []
        self.current: Optional[tuple[float, float]] = None  # running (high, low) while inside

    @property
    def last(self) -> Optional[SessionRange]:
        return self.ranges[-1] if self.ranges else None

    def update(self, bar: Bar) -> list[SessionRange]:
        inside = self.window.contains(sessions.to_ny(bar.time).time())
        out = []
        if inside:
            if self._hi is None:
                self._hi, self._lo, self._start = bar.high, bar.low, bar.time
            else:
                self._hi, self._lo = max(self._hi, bar.high), min(self._lo, bar.low)
            self.current = (self._hi, self._lo)
        elif self._hi is not None:
            r = SessionRange(self.window.name, self._hi, self._lo, self._start, bar.index)
            self.ranges.append(r)
            out.append(r)
            self._hi = self._lo = self._start = None
            self.current = None
        return out


@dataclass
class DayLevels:
    day: pd.Timestamp
    prev_high: Optional[float]
    prev_low: Optional[float]
    midnight_open: Optional[float]


class DailyLevels:
    """Previous trading day's high/low (PDH/PDL) and the New York midnight open.
    PDH/PDL become known on the first bar of the new trading day (18:00 NY)."""

    def __init__(self):
        self._day = None
        self._hi = self._lo = None
        self.prev_high: Optional[float] = None
        self.prev_low: Optional[float] = None
        self.midnight_open: Optional[float] = None

    def update(self, bar: Bar) -> list[DayLevels]:
        day = sessions.trading_day(pd.DatetimeIndex([bar.time]))[0]
        out = []
        if self._day is not None and day != self._day:
            self.prev_high, self.prev_low = self._hi, self._lo
            self._hi = self._lo = None
            self.midnight_open = None
            out.append(DayLevels(day, self.prev_high, self.prev_low, None))
        self._day = day
        self._hi = bar.high if self._hi is None else max(self._hi, bar.high)
        self._lo = bar.low if self._lo is None else min(self._lo, bar.low)
        ny = sessions.to_ny(bar.time)
        if self.midnight_open is None and ny.hour == 0:
            self.midnight_open = bar.open
        return out


def premium_discount(price: float, range_low: float, range_high: float) -> str:
    """'premium' above the 50% of the range, 'discount' below, 'equilibrium' at it."""
    eq = (range_low + range_high) / 2
    return "premium" if price > eq else "discount" if price < eq else "equilibrium"


def retracement(leg_start: float, leg_end: float, ratio: float) -> float:
    """Price at `ratio` retracement of a leg (0 = leg end, 1 = leg start).
    For an up-leg 100 -> 200, retracement(100, 200, 0.705) = 129.5."""
    return leg_end - (leg_end - leg_start) * ratio


def ote_zone(leg_start: float, leg_end: float, low: float = 0.62, high: float = 0.79, sweet: float = 0.705) -> dict:
    """Optimal trade entry band for a leg. Works for up-legs and down-legs."""
    a, b = retracement(leg_start, leg_end, low), retracement(leg_start, leg_end, high)
    return {"top": max(a, b), "bottom": min(a, b), "sweet": retracement(leg_start, leg_end, sweet)}
