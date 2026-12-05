"""The plug-in interface every strategy uses.

A strategy is a small class:

    class MyIdea(Strategy):
        name = "my_idea"
        params = {"risk_ticks": 40}         # defaults, overridable from a config file
        timeframes = ["5min"]               # extra (higher) timeframes you want to see

        def on_bar(self, ctx):
            if ctx.is_flat and ctx.bars.close[-1] > ctx.bars.high[-2]:
                ctx.buy(stop_loss=ctx.bars.low[-1], take_profit=ctx.bars.close[-1] + 20)

on_bar runs once after every bar CLOSES. Inside it you can only see bars that
have already closed; orders you place fill on the NEXT bar at the earliest.
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import pandas as pd

from backtester.engine.orders import LIMIT, LONG, MARKET, SHORT, STOP, Order, Position, Trade
from backtester import sessions

if TYPE_CHECKING:  # pragma: no cover
    from backtester.engine.engine import _Broker


class BarView:
    """Read-only window onto closed bars. Index -1 is the most recent CLOSED bar.

    Arrays are numpy views cut at the current bar, so future bars are
    physically unreachable from strategy code.
    """

    __slots__ = ("_o", "_h", "_l", "_c", "_v", "_t", "_n")

    def __init__(self, o, h, l, c, v, t):
        self._o, self._h, self._l, self._c, self._v, self._t = o, h, l, c, v, t
        self._n = 0

    def _set(self, n: int):
        self._n = n

    def __len__(self) -> int:
        return self._n

    @property
    def open(self) -> np.ndarray:
        return self._o[: self._n]

    @property
    def high(self) -> np.ndarray:
        return self._h[: self._n]

    @property
    def low(self) -> np.ndarray:
        return self._l[: self._n]

    @property
    def close(self) -> np.ndarray:
        return self._c[: self._n]

    @property
    def volume(self) -> np.ndarray:
        return self._v[: self._n]

    @property
    def time(self) -> pd.DatetimeIndex:
        """Bar OPEN times (UTC)."""
        return self._t[: self._n]

    def df(self, last: Optional[int] = None) -> pd.DataFrame:
        a = 0 if last is None else max(0, self._n - last)
        return pd.DataFrame({
            "open": self._o[a:self._n], "high": self._h[a:self._n], "low": self._l[a:self._n],
            "close": self._c[a:self._n], "volume": self._v[a:self._n],
        }, index=self._t[a:self._n])


def _readonly(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    a.setflags(write=False)
    return a


def make_view(df: pd.DataFrame) -> BarView:
    return BarView(
        _readonly(df["open"].to_numpy(float)), _readonly(df["high"].to_numpy(float)),
        _readonly(df["low"].to_numpy(float)), _readonly(df["close"].to_numpy(float)),
        _readonly(df["volume"].to_numpy(float)), df.index,
    )


class Context:
    """What a strategy sees and can do on each closed bar."""

    def __init__(self, broker: "_Broker", params: SimpleNamespace):
        self._b = broker
        self.params = params
        self.state = SimpleNamespace()   # free scratch space for your strategy

    # ---- time -------------------------------------------------------------
    @property
    def i(self) -> int:
        """Index of the bar that just closed."""
        return self._b.i

    @property
    def time(self) -> pd.Timestamp:
        """OPEN time (UTC) of the bar that just closed."""
        return self._b.times[self._b.i]

    @property
    def close_time(self) -> pd.Timestamp:
        """CLOSE time (UTC) of the bar that just closed = 'now'."""
        return self._b.times[self._b.i] + self._b.interval

    @property
    def ny_time(self) -> pd.Timestamp:
        """OPEN time of the bar that just closed, in New York time."""
        return sessions.to_ny(self.time)

    def in_window(self, window: "str | sessions.TimeWindow") -> bool:
        """Was the bar that just closed inside this killzone/session (by its open time)?"""
        w = sessions.KILLZONES[window] if isinstance(window, str) else window
        return w.contains_minutes(int(self._b.ny_minutes[self._b.i]))

    @property
    def new_trading_day(self) -> bool:
        return self._b.new_day[self._b.i]

    @property
    def new_contract(self) -> bool:
        """True on the first bar after a futures roll (prices jump; reset levels)."""
        return self._b.new_contract[self._b.i]

    # ---- data -------------------------------------------------------------
    @property
    def bars(self) -> BarView:
        """Base-timeframe closed bars, up to and including the bar that just closed."""
        return self._b.view

    def tf(self, timeframe: str) -> BarView:
        """Higher-timeframe bars that have FULLY closed by now (declare them in `timeframes`)."""
        return self._b.htf_view(timeframe)

    @property
    def instrument(self):
        return self._b.instrument

    def ticks(self, n: float) -> float:
        """Convert a number of ticks to points (NQ/ES: 4 ticks = 1 point)."""
        return n * self._b.instrument.tick_size

    # ---- account ----------------------------------------------------------
    @property
    def position(self) -> Optional[Position]:
        return self._b.position

    @property
    def is_flat(self) -> bool:
        return self._b.position is None

    @property
    def is_long(self) -> bool:
        return self._b.position is not None and self._b.position.side == LONG

    @property
    def is_short(self) -> bool:
        return self._b.position is not None and self._b.position.side == SHORT

    @property
    def pending_orders(self) -> list[Order]:
        return list(self._b.orders)

    @property
    def trades(self) -> list[Trade]:
        return list(self._b.trades)

    @property
    def equity(self) -> float:
        return self._b.equity_now

    # ---- actions ----------------------------------------------------------
    def buy(self, qty: Optional[int] = None, *, limit: Optional[float] = None, stop: Optional[float] = None,
            stop_loss: Optional[float] = None, take_profit: Optional[float] = None,
            tag: str = "", good_for_bars: Optional[int] = None) -> Order:
        """Go long. No price = market order at the next bar's open.
        limit=price: buy limit (fills if price trades below it).
        stop=price: buy stop (fills when price trades up to it).
        stop_loss / take_profit are absolute prices attached to the position.
        Entry orders only fill while you are flat."""
        return self._b.submit(LONG, qty, limit, stop, stop_loss, take_profit, tag, good_for_bars)

    def sell(self, qty: Optional[int] = None, *, limit: Optional[float] = None, stop: Optional[float] = None,
             stop_loss: Optional[float] = None, take_profit: Optional[float] = None,
             tag: str = "", good_for_bars: Optional[int] = None) -> Order:
        """Go short. Same options as buy()."""
        return self._b.submit(SHORT, qty, limit, stop, stop_loss, take_profit, tag, good_for_bars)

    def close(self, reason: str = "exit") -> None:
        """Exit the open position at the next bar's open (market)."""
        self._b.exit_request = reason if self._b.position is not None else None

    def cancel(self, order: Order) -> None:
        self._b.orders = [o for o in self._b.orders if o.id != order.id]

    def cancel_all(self) -> None:
        self._b.orders = []

    def set_stop_loss(self, price: Optional[float]) -> None:
        """Move the stop on the open position (takes effect from the next bar)."""
        if self._b.position is not None:
            self._b.position.stop_loss = None if price is None else self._b.instrument.round_to_tick(price)

    def set_take_profit(self, price: Optional[float]) -> None:
        if self._b.position is not None:
            self._b.position.take_profit = None if price is None else self._b.instrument.round_to_tick(price)


class Strategy:
    """Base class. Override on_bar (and optionally the other hooks)."""

    name: str = "strategy"
    params: dict[str, Any] = {}
    timeframes: list[str] = []

    def __init__(self, **overrides: Any):
        unknown = set(overrides) - set(self.params)
        if unknown:
            raise ValueError(f"{type(self).__name__} has no parameter(s) {sorted(unknown)}; known: {sorted(self.params)}")
        self.p = SimpleNamespace(**{**self.params, **overrides})

    def on_start(self, ctx: Context) -> None:
        pass

    def on_bar(self, ctx: Context) -> None:
        raise NotImplementedError

    def on_trade_closed(self, ctx: Context, trade: Trade) -> None:
        pass

    def on_end(self, ctx: Context) -> None:
        pass


def load_strategy(spec: str) -> type[Strategy]:
    """'strategies.example_breakout:Breakout' or 'path/to/file.py:ClassName'."""
    if ":" not in spec:
        raise ValueError("strategy spec must look like 'module:ClassName' or 'file.py:ClassName'")
    mod_name, cls_name = spec.rsplit(":", 1)
    if mod_name.endswith(".py"):
        path = Path(mod_name).resolve()
        mspec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(mspec)
        sys.modules[path.stem] = module
        mspec.loader.exec_module(module)
    else:
        module = importlib.import_module(mod_name)
    cls = getattr(module, cls_name)
    if not (isinstance(cls, type) and issubclass(cls, Strategy)):
        raise TypeError(f"{spec} is not a Strategy subclass")
    return cls
