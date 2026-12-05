import numpy as np
import pandas as pd

from backtester.data import make_synthetic_bars, resample_bars, parse_interval


def test_parse_interval():
    assert parse_interval("15s") == pd.Timedelta(seconds=15)
    assert parse_interval("1m") == pd.Timedelta(minutes=1)
    assert parse_interval("5min") == pd.Timedelta(minutes=5)
    assert parse_interval("1h") == pd.Timedelta(hours=1)


def test_1s_to_15s_ohlcv_is_exact():
    s = make_synthetic_bars(start="2024-01-02 14:30:00", periods=600, freq="1s")
    s = s.drop(s.index[[3, 4, 5, 100]])   # seconds with no trades have no bar
    b = resample_bars(s, "15s")
    assert len(b) == 40
    assert (b.index.second % 15 == 0).all()
    for t, row in b.iterrows():
        chunk = s[(s.index >= t) & (s.index < t + pd.Timedelta("15s"))]
        assert row.open == chunk.open.iloc[0]
        assert row.close == chunk.close.iloc[-1]
        assert row.high == chunk.high.max()
        assert row.low == chunk.low.min()
        assert row.volume == chunk.volume.sum()


def test_empty_buckets_are_not_invented():
    s = make_synthetic_bars(start="2024-01-02 14:30:00", periods=60, freq="1s")
    s = s[(s.index.second < 15) | (s.index.second >= 30)]
    b = resample_bars(s, "15s")
    assert len(b) == 3


def test_resample_never_mixes_contracts():
    s = make_synthetic_bars(start="2024-01-02 14:30:00", periods=60, freq="1s", instrument_ids=[(0, 1), (20, 2)])
    b = resample_bars(s, "15s")
    # bucket 14:30:15 contains seconds from both contracts -> split into two rows, keep the new contract's
    assert set(b["instrument_id"]) == {1, 2}
    assert b.index.is_unique
