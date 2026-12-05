"""A deliberately simple example to prove the pipeline works. NOT a trading idea.

Rule: during the NY AM window, if the last closed bar closes above the highest
high of the previous `lookback` bars, buy at the next bar's open. Stop at the
lowest low of those bars, target at `reward_r` times the risk. Mirror for shorts.
"""
from backtester import Strategy


class SimpleBreakout(Strategy):
    name = "example_breakout"
    params = {"lookback": 20, "reward_r": 2.0, "window": "ny_am_index", "max_risk_points": 30.0}

    def on_bar(self, ctx):
        p = self.p
        b = ctx.bars
        if len(b) < p.lookback + 1 or not ctx.is_flat or ctx.pending_orders:
            return
        if not ctx.in_window(p.window):
            return
        hi = b.high[-p.lookback - 1:-1].max()
        lo = b.low[-p.lookback - 1:-1].min()
        close = b.close[-1]
        if close > hi and close - lo <= p.max_risk_points:
            risk = close - lo
            ctx.buy(stop_loss=lo, take_profit=close + p.reward_r * risk, tag="breakout_long")
        elif close < lo and hi - close <= p.max_risk_points:
            risk = hi - close
            ctx.sell(stop_loss=hi, take_profit=close - p.reward_r * risk, tag="breakout_short")
