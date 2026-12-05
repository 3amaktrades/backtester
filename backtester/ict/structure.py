"""Market structure: break of structure (BOS), market structure shift (MSS),
and the order block left behind by the move."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from backtester.ict.base import Bar
from backtester.ict.swings import Swing, SwingDetector


@dataclass
class Zone:
    top: float
    bottom: float
    index: int            # the candle that forms the zone
    time: pd.Timestamp

    @property
    def mid(self) -> float:
        return (self.top + self.bottom) / 2


@dataclass
class StructureBreak:
    kind: str                  # "BOS" (with the trend) or "MSS" (against it: a shift)
    direction: str             # "bullish" or "bearish"
    level: float               # the swing price that was broken
    swing: Swing
    index: int                 # bar that broke it (= known_at)
    time: pd.Timestamp
    order_block: Optional[Zone] = None

    @property
    def known_at(self) -> int:
        return self.index


class MarketStructure:
    """Tracks trend from swing breaks.

    Bullish break: price closes (or wicks, break_on="wick") above the latest
    confirmed swing high. If the trend was bearish it is an MSS, else a BOS.
    Each swing can only be broken once.

    Order block for a bullish break: the last down-close candle before the
    break (scanning back from the break bar); zone = its full range, or its
    body with ob_mode="body". Mirror image for bearish.
    """

    def __init__(self, swing_left: int = 2, swing_right: Optional[int] = None,
                 break_on: str = "close", ob_mode: str = "range", ob_lookback: int = 50):
        self.swings = SwingDetector(swing_left, swing_right)
        self.break_on = break_on
        self.ob_mode = ob_mode
        self.trend: Optional[str] = None
        self.breaks: list[StructureBreak] = []
        self._hist: deque[Bar] = deque(maxlen=ob_lookback)
        self._open_high: Optional[Swing] = None   # latest unbroken swing high
        self._open_low: Optional[Swing] = None

    @property
    def last_break(self) -> Optional[StructureBreak]:
        return self.breaks[-1] if self.breaks else None

    def _ob(self, want_bearish_candle: bool) -> Optional[Zone]:
        for b in list(self._hist)[-2::-1]:   # skip the break bar itself, walk back
            if (b.bearish if want_bearish_candle else b.bullish):
                top, bot = (max(b.open, b.close), min(b.open, b.close)) if self.ob_mode == "body" else (b.high, b.low)
                return Zone(top, bot, b.index, b.time)
        return None

    def update(self, bar: Bar) -> list[StructureBreak]:
        self._hist.append(bar)
        out = []
        up_px = bar.close if self.break_on == "close" else bar.high
        dn_px = bar.close if self.break_on == "close" else bar.low
        sh, sl = self._open_high, self._open_low
        if sh is not None and up_px > sh.price:
            kind = "MSS" if self.trend == "bearish" else "BOS"
            out.append(StructureBreak(kind, "bullish", sh.price, sh, bar.index, bar.time, self._ob(True)))
            self.trend, self._open_high = "bullish", None
        if sl is not None and dn_px < sl.price:
            kind = "MSS" if self.trend == "bullish" else "BOS"
            out.append(StructureBreak(kind, "bearish", sl.price, sl, bar.index, bar.time, self._ob(False)))
            self.trend, self._open_low = "bearish", None
        for s in self.swings.update(bar):   # swings confirmed by this bar become breakable from the next bar
            if s.kind == "high":
                self._open_high = s
            else:
                self._open_low = s
        self.breaks.extend(out)
        return out
