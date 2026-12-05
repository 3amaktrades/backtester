"""New York time helpers: trading day, sessions, killzones.

All data stays in UTC. We convert to America/New_York only to ask "what time
is it in New York", which handles daylight saving automatically.

Time windows are [start, end): a bar belongs to a window if its OPEN time in
New York is >= start and < end. Windows may wrap midnight (e.g. Asia 20:00-00:00).
These defaults are starting points; ICT sources disagree, so override them in
your strategy settings.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import time

import numpy as np
import pandas as pd

NY = "America/New_York"


@dataclass(frozen=True)
class TimeWindow:
    name: str
    start: time
    end: time

    def contains(self, t: time) -> bool:
        if self.start <= self.end:
            return self.start <= t < self.end
        return t >= self.start or t < self.end  # wraps midnight

    def contains_minutes(self, m: int) -> bool:
        """Same test using minutes since New York midnight (fast path for the engine)."""
        s = self.start.hour * 60 + self.start.minute
        e = self.end.hour * 60 + self.end.minute
        return s <= m < e if s <= e else (m >= s or m < e)


def _t(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def window(name: str, start: str, end: str) -> TimeWindow:
    return TimeWindow(name, _t(start), _t(end))


# Defaults (New York time). Edit or override per strategy.
KILLZONES: dict[str, TimeWindow] = {
    "asia": window("asia", "20:00", "00:00"),
    "london": window("london", "02:00", "05:00"),
    "ny_am": window("ny_am", "07:00", "10:00"),
    "ny_am_index": window("ny_am_index", "08:30", "11:00"),
    "ny_lunch": window("ny_lunch", "12:00", "13:00"),
    "ny_pm": window("ny_pm", "13:30", "16:00"),
    "silver_bullet_london": window("silver_bullet_london", "03:00", "04:00"),
    "silver_bullet_am": window("silver_bullet_am", "10:00", "11:00"),
    "silver_bullet_pm": window("silver_bullet_pm", "14:00", "15:00"),
    "rth": window("rth", "09:30", "16:00"),
}


def to_ny(ts) -> pd.Timestamp | pd.DatetimeIndex:
    if isinstance(ts, (pd.DatetimeIndex, pd.Timestamp)):
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        return ts.tz_convert(NY)
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert(NY)


def in_window(ts, win: TimeWindow | str) -> bool:
    w = KILLZONES[win] if isinstance(win, str) else win
    return w.contains(to_ny(ts).time())


def window_mask(index: pd.DatetimeIndex, win: TimeWindow | str) -> np.ndarray:
    """Boolean array: which bars (by open time) fall inside the window."""
    w = KILLZONES[win] if isinstance(win, str) else win
    ny = to_ny(index)
    mins = ny.hour * 60 + ny.minute
    s = w.start.hour * 60 + w.start.minute
    e = w.end.hour * 60 + w.end.minute
    mins = np.asarray(mins)
    if s <= e:
        return (mins >= s) & (mins < e)
    return (mins >= s) | (mins < e)


def trading_day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """CME trading day: a session that opens 18:00 New York belongs to the next
    calendar day (Sunday 18:00 -> Monday). Returns tz-naive dates."""
    ny = to_ny(index)
    shifted = ny + pd.Timedelta(hours=6)  # 18:00 -> 00:00 next day
    return pd.DatetimeIndex(shifted.tz_localize(None).normalize())
