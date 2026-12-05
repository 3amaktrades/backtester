"""Shared bits for the ICT concept detectors.

Every detector is *incremental*: you feed it one CLOSED bar at a time with
update(bar) and it tells you what became known at that bar. Because it never
sees a bar before it closes, it cannot leak future information. Each event
records `known_at` (the bar index where the backtest may first use it), which
is often later than the bar where the pattern visually "starts".
"""
from __future__ import annotations

from typing import Iterable, NamedTuple

import pandas as pd


class Bar(NamedTuple):
    index: int
    time: pd.Timestamp     # bar OPEN time (UTC)
    open: float
    high: float
    low: float
    close: float

    @classmethod
    def last(cls, view) -> "Bar":
        """Most recent closed bar from a strategy's ctx.bars (or ctx.tf(...))."""
        i = len(view) - 1
        return cls(i, view.time[i], float(view.open[i]), float(view.high[i]), float(view.low[i]), float(view.close[i]))

    @property
    def bullish(self) -> bool:
        return self.close > self.open

    @property
    def bearish(self) -> bool:
        return self.close < self.open


def iter_bars(df: pd.DataFrame) -> Iterable[Bar]:
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    for i in range(len(df)):
        yield Bar(i, df.index[i], float(o[i]), float(h[i]), float(l[i]), float(c[i]))


def run_detector(detector, df: pd.DataFrame) -> list:
    """Feed a whole DataFrame through a detector bar by bar; collect all events.
    Handy for studying a pattern outside a backtest. Same no-lookahead rules."""
    events = []
    for bar in iter_bars(df):
        events.extend(detector.update(bar) or [])
    return events
