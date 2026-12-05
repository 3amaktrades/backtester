"""Fill rules: every price here is hand-checkable."""
import pandas as pd
import pytest

from backtester import Backtest, BacktestConfig, CostModel, Strategy
from tests.conftest import make_bars

NO_COST = CostModel(commission_per_side=0.0, slippage_ticks=0.0)


class Script(Strategy):
    """Places pre-scripted orders: {bar_index: (method, kwargs)}."""
    name = "script"
    params = {"plan": {}}

    def on_bar(self, ctx):
        step = self.p.plan.get(ctx.i)
        if step:
            method, kw = step
            getattr(ctx, method)(**kw)


def run(rows, plan, costs=NO_COST, fine=None, freq="1min", **cfg):
    bars = make_bars(rows, freq=freq)
    conf = BacktestConfig(symbol="NQ", bar_interval=freq, costs=costs, **cfg)
    return Backtest(Script(plan=plan), bars, conf, fine_bars=fine).run()


FLAT = (100, 101, 99, 100)


def test_market_order_fills_at_next_bar_open():
    rows = [FLAT, (102, 103, 101, 102), (104, 105, 103, 104), FLAT]
    res = run(rows, {0: ("buy", {}), 1: ("close", {})})
    t = res.trades.iloc[0]
    assert t.entry_price == 102        # bar 1 open, not bar 0 close
    assert t.exit_price == 104         # bar 2 open
    assert t.entry_time == res.equity.index[0]  # entered at bar 1 open == bar 0 close time


def test_slippage_and_commission_math():
    rows = [FLAT, (102, 103, 101, 102), (104, 105, 103, 104), FLAT]
    costs = CostModel(commission_per_side=2.5, slippage_ticks=1)
    res = run(rows, {0: ("buy", {}), 1: ("close", {})}, costs=costs)
    t = res.trades.iloc[0]
    assert t.entry_price == 102.25 and t.exit_price == 103.75
    assert t.gross_pnl == pytest.approx(1.5 * 20)   # NQ $20/point
    assert t.commission == 5.0
    assert t.net_pnl == pytest.approx(25.0)


def test_es_point_value():
    rows = [FLAT, (100, 101, 99, 100), (101, 102, 100, 101), FLAT]
    bars = make_bars(rows)
    res = Backtest(Script(plan={0: ("buy", {}), 1: ("close", {})}), bars,
                   BacktestConfig(symbol="ES", bar_interval="1min", costs=NO_COST)).run()
    assert res.trades.iloc[0].gross_pnl == 50.0


def test_limit_needs_trade_through_by_default():
    rows = [FLAT, (100, 100.5, 98.0, 99), (99, 99.5, 97.75, 98), FLAT]
    # bar 1 low touches 98.00 exactly -> no fill; bar 2 trades through -> fill at 98
    res = run(rows, {0: ("buy", {"limit": 98.0})})
    t = res.trades.iloc[0]
    assert t.entry_price == 98.0
    assert t.entry_time == make_bars(rows).index[2]


def test_limit_touch_mode():
    rows = [FLAT, (100, 100.5, 98.0, 99), FLAT, FLAT]
    res = run(rows, {0: ("buy", {"limit": 98.0})}, limit_fill="touch")
    assert res.trades.iloc[0].entry_time == make_bars(rows).index[1]


def test_limit_gap_fills_at_better_open():
    rows = [FLAT, (97, 98, 96, 97), FLAT]
    res = run(rows, {0: ("buy", {"limit": 98.0})})
    assert res.trades.iloc[0].entry_price == 97


def test_stop_entry_and_gap_through_stop():
    rows = [FLAT, (100, 102, 99, 101), FLAT]
    res = run(rows, {0: ("buy", {"stop": 101.5})})
    assert res.trades.iloc[0].entry_price == 101.5
    rows = [FLAT, (103, 104, 102, 103), FLAT]
    res = run(rows, {0: ("buy", {"stop": 101.5})})
    assert res.trades.iloc[0].entry_price == 103   # gapped above the stop: fill at the open


def test_stop_loss_hit():
    rows = [FLAT, (100, 100.5, 99.5, 100), (100, 100.5, 97, 98), FLAT]
    res = run(rows, {0: ("buy", {"stop_loss": 98.0, "take_profit": 110.0})})
    t = res.trades.iloc[0]
    assert t.exit_reason == "stop" and t.exit_price == 98.0
    assert t.r_multiple == pytest.approx(-1.0)


def test_stop_loss_gap_fills_at_open():
    rows = [FLAT, (100, 100.5, 99.5, 100), (95, 96, 94, 95), FLAT]
    res = run(rows, {0: ("buy", {"stop_loss": 98.0})})
    assert res.trades.iloc[0].exit_price == 95


def test_take_profit_needs_trade_through():
    rows = [FLAT, (100, 100.5, 99.5, 100), (100, 105, 99.5, 104), (104, 105.25, 103, 104), FLAT]
    res = run(rows, {0: ("buy", {"stop_loss": 95.0, "take_profit": 105.0})})
    t = res.trades.iloc[0]
    assert t.exit_reason == "target" and t.exit_price == 105.0
    assert t.exit_time == make_bars(rows).index[3]   # bar 2 only touched 105


def test_same_bar_stop_and_target_assumes_stop():
    rows = [FLAT, (100, 100.5, 99.5, 100), (100, 106, 94, 100), FLAT]
    res = run(rows, {0: ("buy", {"stop_loss": 95.0, "take_profit": 105.0})})
    t = res.trades.iloc[0]
    assert t.exit_reason == "stop" and bool(t.ambiguous)
    assert res.stats["ambiguous_stop_assumed"] == 1


def test_same_bar_resolved_with_1s_data():
    # 15s bars; bar 2 hits both 95 and 105. 1s data shows target came first.
    rows = [FLAT, (100, 100.5, 99.5, 100), (100, 106, 94, 100), FLAT]
    bars = make_bars(rows, freq="15s")
    t2 = bars.index[2]
    fine_rows = [(100, 101, 99.5, 101)] + [(101, 106, 101, 105.5)] + [(105.5, 105.5, 94, 95)] + [(95, 100, 95, 100)] * 12
    fine = make_bars(fine_rows, start=str(t2.tz_localize(None)), freq="1s")
    res = Backtest(Script(plan={0: ("buy", {"stop_loss": 95.0, "take_profit": 105.0})}), bars,
                   BacktestConfig(symbol="NQ", bar_interval="15s", costs=NO_COST), fine_bars=fine).run()
    t = res.trades.iloc[0]
    assert t.exit_reason == "target" and t.exit_price == 105.0 and not t.ambiguous
    assert res.stats["ambiguous_resolved_with_fine_data"] == 1
    assert t.exit_time == fine.index[1]


def test_entry_mid_bar_does_not_credit_target_same_bar():
    rows = [FLAT, (100, 106, 97, 101), (101, 101.5, 100.5, 101), FLAT]
    res = run(rows, {0: ("buy", {"limit": 98.0, "stop_loss": 90.0, "take_profit": 105.0})})
    t = res.trades.iloc[0]
    assert t.exit_reason == "end_of_data"   # never credited the 106 high in the entry bar


def test_short_side_mirror():
    rows = [FLAT, (100, 100.5, 99.5, 100), (100, 100.5, 94.5, 95), FLAT]
    res = run(rows, {0: ("sell", {"stop_loss": 103.0, "take_profit": 95.0})})
    t = res.trades.iloc[0]
    assert t.side == "short" and t.exit_reason == "target" and t.exit_price == 95.0
    assert t.gross_pnl == 100.0


def test_order_expiry():
    rows = [FLAT, FLAT, FLAT, (100, 100, 90, 95)]
    res = run(rows, {0: ("buy", {"limit": 95.0, "good_for_bars": 2})})
    assert len(res.trades) == 0


def test_moving_stop_to_breakeven():
    rows = [FLAT, (100, 104, 99.5, 104), (104, 104.5, 99, 100), FLAT]
    plan = {0: ("buy", {"stop_loss": 95.0}), 1: ("set_stop_loss", {"price": 100.0})}
    res = run(rows, plan)
    t = res.trades.iloc[0]
    assert t.exit_reason == "stop" and t.exit_price == 100.0
    assert t.initial_stop == 95.0


def test_entry_orders_wait_until_flat():
    rows = [FLAT, FLAT, FLAT, FLAT, FLAT]
    plan = {0: ("buy", {}), 1: ("buy", {}), 2: ("close", {})}
    res = run(rows, plan)
    # a market buy placed while already long is cancelled, not queued for later
    assert len(res.trades) == 1
