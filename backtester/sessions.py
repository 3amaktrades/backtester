"""New York time helpers: trading day, sessions, killzones.

All data stays in UTC. We convert to America/New_York only to ask "what time
is it in New York", which handles daylight saving automatically.

Time windows are [start, end): a bar belongs to a window if its OPEN time in
New York is >= start and < end. Windows may wrap midnight (e.g. Asia 20:00-00:00).
SESSIONS below are the user's standard hours; use them unless a test says otherwise.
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


# The user's standard sessions (New York time, ICT standard; confirmed Dec 13 2026).
# Every new study and strategy should use these. Edit here, not per study.
SESSIONS: dict[str, TimeWindow] = {
    "asia": window("asia", "20:00", "00:00"),
    "london": window("london", "02:00", "05:00"),
    "ny_premarket": window("ny_premarket", "08:00", "09:30"),   # 8:30 news inside
    "ny_am": window("ny_am", "09:30", "12:00"),
    "ny_lunch": window("ny_lunch", "12:00", "13:30"),
    "ny_pm": window("ny_pm", "13:30", "16:00"),
}

# ICT macros (New York time).
MACROS: dict[str, TimeWindow] = {
    "macro_0950": window("macro_0950", "09:50", "10:10"),
    "macro_1050": window("macro_1050", "10:50", "11:10"),
    "macro_1350": window("macro_1350", "13:50", "14:10"),
}

# Key clock times (New York).
FUTURES_OPEN = _t("18:00")      # new trading day starts; previous day H/L = 18:00 -> 17:00
MIDNIGHT_OPEN = _t("00:00")
DAY_CLOSE = _t("17:00")

# Everything that can be looked up by name (in_window, window_mask, SessionRangeTracker, ctx.in_window).
KILLZONES: dict[str, TimeWindow] = {
    **SESSIONS,
    **MACROS,
    "rth": window("rth", "09:30", "16:00"),
    "overnight": window("overnight", "18:00", "09:30"),     # futures open to NY open
    # Older ICT killzone variants, kept under their own names so old configs still run.
    "ny_am_killzone": window("ny_am_killzone", "07:00", "10:00"),
    "ny_am_index": window("ny_am_index", "08:30", "11:00"),
    "silver_bullet_london": window("silver_bullet_london", "03:00", "04:00"),
    "silver_bullet_am": window("silver_bullet_am", "10:00", "11:00"),
    "silver_bullet_pm": window("silver_bullet_pm", "14:00", "15:00"),
}


def session_label(ts) -> "str | pd.Series":
    """Which standard session a time falls in ('asia', 'london', ...), or the gap between them:
    'futures_open' (18:00-20:00), 'after_midnight' (00:00-02:00), 'pre_premarket' (05:00-08:00),
    'after_close' (16:00-18:00)."""
    ny = to_ny(ts)
    mins = (ny.hour * 60 + ny.minute) if isinstance(ny, pd.Timestamp) else np.asarray(ny.hour * 60 + ny.minute)

    def one(m: int) -> str:
        for name, w in SESSIONS.items():
            if w.contains_minutes(int(m)):
                return name
        if 18 * 60 <= m < 20 * 60:
            return "futures_open"
        if m < 2 * 60:
            return "after_midnight"
        if 5 * 60 <= m < 8 * 60:
            return "pre_premarket"
        return "after_close"

    if isinstance(ny, pd.Timestamp):
        return one(mins)
    return pd.Series([one(m) for m in mins], index=ts if isinstance(ts, pd.DatetimeIndex) else None)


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
