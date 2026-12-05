"""Strategy-agnostic backtester for NQ/ES futures.

Conventions used everywhere in this package:
  * Bars are a pandas DataFrame with columns open, high, low, close, volume,
    indexed by the bar's OPEN time in UTC (this is Databento's convention).
  * A bar is "closed" (usable by a strategy) at open time + bar interval.
  * Prices are raw (unadjusted) contract prices.
"""
from backtester.engine.strategy import Strategy, Context
from backtester.engine.engine import Backtest, BacktestConfig, CostModel
from backtester.instruments import Instrument, get_instrument

__all__ = ["Strategy", "Context", "Backtest", "BacktestConfig", "CostModel", "Instrument", "get_instrument"]
__version__ = "0.1.0"
