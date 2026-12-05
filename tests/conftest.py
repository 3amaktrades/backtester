import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_bars(rows, start="2024-03-05 14:30", freq="1min", ids=None):
    """rows: list of (open, high, low, close). Index = UTC open times."""
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=len(rows), freq=freq, name="ts_event")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float)
    df["volume"] = 10
    if ids is not None:
        df["instrument_id"] = ids
    return df


@pytest.fixture
def bars_factory():
    return make_bars
