import json

import numpy as np
import pandas as pd
import pytest

from backtester import Backtest, BacktestConfig, CostModel, Strategy
from backtester.data import make_synthetic_bars, roll_boundaries
from backtester.data.store import load_bars, save_bars
from backtester.sessions import in_window, trading_day, window_mask
from backtester.stats import compute_stats, max_drawdown
from tests.conftest import make_bars

NO_COST = CostModel(0.0, 0.0)


class AlwaysLong(Strategy):
    params = {}

    def on_bar(self, ctx):
        if ctx.is_flat and not ctx.pending_orders:
            ctx.buy()


def test_roll_detection_and_forced_exit():
    rows = [(100, 101, 99, 100)] * 6
    bars = make_bars(rows, ids=[1, 1, 1, 2, 2, 2])
    assert roll_boundaries(bars).tolist() == [False, False, True, False, False, False]
    bars.iloc[3:, :4] += 50   # unadjusted jump
    res = Backtest(AlwaysLong(), bars, BacktestConfig(bar_interval="1min", costs=NO_COST)).run()
    first = res.trades.iloc[0]
    assert first.exit_reason == "roll" and first.exit_price == 100   # never carried across the +50 jump
    assert (res.trades.pnl_points.abs() < 50).all()
    assert res.stats["forced_roll_exits"] == 1


def test_force_flat_at_new_york_time():
    # 15:50..16:05 NY on 2024-01-10 (EST = UTC-5)
    bars = make_bars([(100, 101, 99, 100)] * 16, start="2024-01-10 20:50", freq="1min")
    res = Backtest(AlwaysLong(), bars, BacktestConfig(bar_interval="1min", costs=NO_COST, force_flat_at="15:55")).run()
    t = res.trades.iloc[0]
    assert t.exit_reason == "time"
    assert t.exit_time == pd.Timestamp("2024-01-10 20:55", tz="UTC")   # close of the 15:54 bar


def test_killzones_handle_daylight_saving():
    winter = pd.Timestamp("2024-01-10 14:30", tz="UTC")   # 09:30 NY (EST)
    summer = pd.Timestamp("2024-07-10 13:30", tz="UTC")   # 09:30 NY (EDT)
    assert in_window(winter, "ny_am") and in_window(summer, "ny_am")
    assert not in_window(pd.Timestamp("2024-07-10 16:00", tz="UTC"), "ny_am")   # 12:00 NY = lunch
    assert in_window(pd.Timestamp("2024-07-10 16:00", tz="UTC"), "ny_lunch")
    assert in_window(pd.Timestamp("2024-01-10 14:55", tz="UTC"), "macro_0950")  # 09:55 NY
    idx = pd.DatetimeIndex(["2024-01-10 01:30", "2024-01-10 05:00", "2024-01-10 07:00"], tz="UTC")  # 20:30, 00:00, 02:00 NY
    assert window_mask(idx, "asia").tolist() == [True, False, False]
    assert window_mask(idx, "london").tolist() == [False, False, True]


def test_session_label_standard_hours():
    from backtester.sessions import session_label
    idx = pd.DatetimeIndex(["2024-01-10 23:30", "2024-01-11 01:30", "2024-01-11 05:30",
                            "2024-01-11 08:00", "2024-01-11 11:00", "2024-01-11 13:30"], tz="UTC")
    # 18:30, 20:30, 00:30, 03:00, 06:00, 08:30 NY
    assert session_label(idx).tolist() == ["futures_open", "asia", "after_midnight", "london", "pre_premarket", "ny_premarket"]


def test_trading_day_starts_18_ny():
    idx = pd.DatetimeIndex(["2024-01-10 22:59", "2024-01-10 23:00"], tz="UTC")   # 17:59, 18:00 NY
    d = trading_day(idx)
    assert str(d[0].date()) == "2024-01-10" and str(d[1].date()) == "2024-01-11"


def test_max_drawdown():
    eq = pd.Series([100, 120, 90, 130, 110.0])
    dd, pct = max_drawdown(eq)
    assert dd == 30 and pct == pytest.approx(25.0)


def test_stats_numbers():
    trades = pd.DataFrame({
        "net_pnl": [100.0, -50.0, 200.0, -50.0], "commission": [5.0] * 4, "r_multiple": [2, -1, 4, -1],
        "side": ["long", "short", "long", "long"], "bars_held": [1, 2, 3, 4], "ambiguous": [False] * 4,
        "exit_reason": ["target", "stop", "target", "stop"],
    })
    idx = pd.date_range("2024-01-10 15:00", periods=4, freq="1D", tz="UTC")
    eq = pd.Series(1000 + trades.net_pnl.cumsum().to_numpy(), index=idx)
    s = compute_stats(trades, eq, 1000.0)
    assert s["net_pnl"] == 200
    assert s["win_rate_pct"] == 50
    assert s["profit_factor"] == pytest.approx(3.0)
    assert s["expectancy"] == pytest.approx(50.0)
    assert s["avg_r"] == pytest.approx(1.0)
    assert s["max_consecutive_losses"] == 1
    assert s["max_drawdown"] == 50
    assert s["sharpe"] is not None


def test_parquet_roundtrip_and_report(tmp_path):
    df = make_synthetic_bars(periods=300, freq="15s")
    p = save_bars(df, tmp_path / "x.parquet")
    back = load_bars(p, start="2024-01-02 14:31")
    assert back.index[0] == pd.Timestamp("2024-01-02 14:31", tz="UTC")
    res = Backtest(AlwaysLong(), back, BacktestConfig(bar_interval="15s")).run()
    out = res.save(tmp_path / "res")
    for f in ("trades.csv", "equity.csv", "stats.json", "report.html", "summary.txt"):
        assert (out / f).exists()
    assert json.loads((out / "stats.json").read_text())["stats"]["trades"] == len(res.trades)


def test_unknown_param_is_rejected():
    from strategies.example_breakout import SimpleBreakout
    with pytest.raises(ValueError):
        SimpleBreakout(lookbak=5)
