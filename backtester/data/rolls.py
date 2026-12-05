"""Futures roll handling for unadjusted continuous data.

Databento's NQ.v.0 / ES.v.0 are unadjusted: when the front contract changes,
the price jumps by the calendar spread. A trade must never be held across that
jump, so the engine flattens positions on the last bar before a roll.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def roll_boundaries(bars: pd.DataFrame) -> np.ndarray:
    """Boolean array: True on the LAST bar of each contract (before a roll).

    Uses the `instrument_id` column. Without it, no rolls are detected.
    """
    n = len(bars)
    out = np.zeros(n, dtype=bool)
    if "instrument_id" not in bars.columns or n < 2:
        return out
    ids = bars["instrument_id"].to_numpy()
    out[:-1] = ids[1:] != ids[:-1]
    return out


def roll_table(bars: pd.DataFrame) -> pd.DataFrame:
    """One row per roll: time, old/new contract, and the price jump."""
    mask = roll_boundaries(bars)
    idx = np.flatnonzero(mask)
    rows = []
    for i in idx:
        rows.append({
            "last_bar_old": bars.index[i],
            "first_bar_new": bars.index[i + 1],
            "old_instrument_id": bars["instrument_id"].iat[i],
            "new_instrument_id": bars["instrument_id"].iat[i + 1],
            "old_close": bars["close"].iat[i],
            "new_open": bars["open"].iat[i + 1],
        })
    return pd.DataFrame(rows)
