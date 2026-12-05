"""Orders, positions and closed trades."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import pandas as pd

LONG, SHORT = 1, -1
MARKET, LIMIT, STOP = "market", "limit", "stop"


@dataclass
class Order:
    id: int
    side: int                    # +1 buy/long, -1 sell/short
    qty: int
    type: str                    # market | limit | stop
    price: Optional[float]       # trigger price for limit/stop, None for market
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    tag: str = ""
    submitted_idx: int = -1      # bar index whose close created it; can fill from submitted_idx + 1
    expires_idx: Optional[int] = None  # cancelled after this bar if still unfilled


@dataclass
class Position:
    side: int
    qty: int
    entry_price: float
    entry_time: pd.Timestamp
    entry_idx: int
    stop_loss: Optional[float]
    take_profit: Optional[float]
    tag: str = ""
    entry_type: str = MARKET
    initial_stop: Optional[float] = None
    max_favorable: float = 0.0   # best move in points while open (MFE)
    max_adverse: float = 0.0     # worst move in points while open (MAE)

    @property
    def is_long(self) -> bool:
        return self.side == LONG


@dataclass
class Trade:
    side: str
    qty: int
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    exit_reason: str
    pnl_points: float
    gross_pnl: float
    commission: float
    net_pnl: float
    r_multiple: Optional[float]
    initial_stop: Optional[float]
    take_profit: Optional[float]
    mfe_points: float
    mae_points: float
    bars_held: int
    tag: str = ""
    entry_type: str = MARKET
    ambiguous: bool = False      # stop and target were both inside one bar and stop was assumed

    def to_dict(self) -> dict:
        return asdict(self)
