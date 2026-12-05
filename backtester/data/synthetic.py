"""Fake but realistic-looking price data for tests and demos (no account needed)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_bars(
    start: str = "2024-01-02 14:30",
    periods: int = 2000,
    freq: str = "1s",
    start_price: float = 17000.0,
    tick: float = 0.25,
    vol_ticks: float = 1.5,
    seed: int = 7,
    instrument_ids: list[tuple[int, int]] | None = None,
) -> pd.DataFrame:
    """Random-walk OHLCV bars on the tick grid, indexed by UTC open time.

    instrument_ids: optional [(bar_position, id), ...] to simulate contract rolls,
    e.g. [(0, 1), (1000, 2)] switches contract at bar 1000 (with a price jump).
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=periods, freq=freq, name="ts_event")
    steps = rng.normal(0, vol_ticks, periods).round() * tick
    close = start_price + np.cumsum(steps)
    open_ = np.r_[start_price, close[:-1]]
    wick_up = np.abs(rng.normal(0, vol_ticks / 2, periods)).round() * tick
    wick_dn = np.abs(rng.normal(0, vol_ticks / 2, periods)).round() * tick
    high = np.maximum(open_, close) + wick_up
    low = np.minimum(open_, close) - wick_dn
    vol = rng.integers(1, 50, periods)
    df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol}, index=idx)
    if instrument_ids:
        ids = np.zeros(periods, dtype=np.int64)
        for pos, iid in sorted(instrument_ids):
            ids[pos:] = iid
        df["instrument_id"] = ids
        # add a calendar-spread jump at each roll, like real unadjusted data
        for pos, _ in sorted(instrument_ids)[1:]:
            df.iloc[pos:, :4] += 50.0
    return df
