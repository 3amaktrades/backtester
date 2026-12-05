"""Contract specs for the futures we trade.

Point value = dollars per 1.00 point move per contract.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Instrument:
    root: str
    tick_size: float
    point_value: float

    @property
    def tick_value(self) -> float:
        return self.tick_size * self.point_value

    def round_to_tick(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, 10)


INSTRUMENTS: dict[str, Instrument] = {
    "NQ": Instrument("NQ", 0.25, 20.0),    # $5.00 per tick
    "ES": Instrument("ES", 0.25, 50.0),    # $12.50 per tick
    "MNQ": Instrument("MNQ", 0.25, 2.0),   # $0.50 per tick
    "MES": Instrument("MES", 0.25, 5.0),   # $1.25 per tick
}


_CONTRACT_RE = re.compile(r"^([A-Z]+?)(?:[FGHJKMNQUVXZ]\d{1,2})?$")


def get_instrument(symbol: str) -> Instrument:
    """Accepts 'NQ', 'NQ.v.0', 'NQ.c.0', 'NQH5', 'MNQZ24' ..."""
    s = symbol.upper().split(".")[0]
    m = _CONTRACT_RE.match(s)
    root = m.group(1) if m else s
    if root not in INSTRUMENTS:
        raise KeyError(f"Unknown instrument {symbol!r}; add it to backtester/instruments.py")
    return INSTRUMENTS[root]
