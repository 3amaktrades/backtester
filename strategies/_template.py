"""Template for a new strategy. Copy this file, rename the class, fill in on_bar.

Everything you can use inside on_bar(ctx):
  ctx.bars.open/high/low/close/volume  numpy arrays of CLOSED bars; [-1] = the bar that just closed
  ctx.bars.time                        their open times (UTC)
  ctx.tf("5min")                       closed higher-timeframe bars (list them in `timeframes`)
  ctx.ny_time, ctx.in_window("ny_am")  New York clock and killzones (see backtester/sessions.py)
  ctx.new_trading_day, ctx.new_contract
  ctx.is_flat, ctx.is_long, ctx.is_short, ctx.position, ctx.pending_orders
  ctx.buy(...), ctx.sell(...)          market (no price), limit=..., or stop=...; with stop_loss=, take_profit=
  ctx.close(), ctx.cancel_all(), ctx.set_stop_loss(price), ctx.set_take_profit(price)
  ctx.ticks(n)                         n ticks in points
  self.p.<name>                        your parameters (defaults below, override in the config file)

ICT building blocks (backtester/ict): feed each one the bar that just closed:
  bar = Bar.last(ctx.bars)
  new_gaps  = self.fvg.update(bar)        # FVGDetector
  new_swings = self.swings.update(bar)    # SwingDetector
  breaks    = self.structure.update(bar)  # MarketStructure -> BOS / MSS (+ order block)
  sweeps    = self.liq.update(bar)        # SweepDetector (add levels with self.liq.add_level)
  ranges    = self.asia.update(bar)       # SessionRangeTracker("asia")
"""
from backtester import Strategy
from backtester.ict import Bar, FVGDetector, MarketStructure, SessionRangeTracker, SweepDetector


class MyStrategy(Strategy):
    name = "my_strategy"
    params = {
        "window": "ny_am",
    }
    timeframes: list[str] = []   # e.g. ["5min", "1h"]

    def on_start(self, ctx):
        self.fvg = FVGDetector(min_size=ctx.ticks(4))
        self.structure = MarketStructure(swing_left=2)
        self.liq = SweepDetector()
        self.asia = SessionRangeTracker("asia")

    def on_bar(self, ctx):
        if ctx.new_contract:        # prices jump at a roll; old levels are meaningless
            self.on_start(ctx)
        bar = Bar.last(ctx.bars)
        self.fvg.update(bar)
        self.structure.update(bar)
        for r in self.asia.update(bar):
            self.liq.add_level(r.high, "high", "asia")
            self.liq.add_level(r.low, "low", "asia")
        self.liq.update(bar)

        # --- your entry rules go here ---
