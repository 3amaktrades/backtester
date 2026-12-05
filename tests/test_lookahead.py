"""Proof that strategies and detectors cannot see the future.

Main idea: run the same strategy on real-looking data, then on a copy whose
bars after time T are replaced with random garbage. If anything before T
changes, information leaked backwards from the future.
"""
import numpy as np
import pandas as pd
import pytest

from backtester import Backtest, BacktestConfig, Strategy
from backtester.data import make_synthetic_bars, resample_bars
from backtester.ict import (Bar, FVGDetector, MarketStructure, SessionRangeTracker, SwingDetector,
                            SweepDetector, run_detector)
from strategies.example_breakout import SimpleBreakout


def scramble_after(df: pd.DataFrame, cut: int, seed: int = 1) -> pd.DataFrame:
    out = df.copy()
    rng = np.random.default_rng(seed)
    n = len(out) - cut
    base = rng.uniform(15000, 19000, n)
    out.iloc[cut:, out.columns.get_loc("open")] = base
    out.iloc[cut:, out.columns.get_loc("close")] = base + rng.uniform(-50, 50, n)
    out.iloc[cut:, out.columns.get_loc("high")] = np.maximum(out.open.iloc[cut:], out.close.iloc[cut:]) + 40
    out.iloc[cut:, out.columns.get_loc("low")] = np.minimum(out.open.iloc[cut:], out.close.iloc[cut:]) - 40
    return out


class Recorder(Strategy):
    """Logs everything it sees and trades every ICT event, so any leak shows up."""
    name = "recorder"
    params = {}
    timeframes = ["1min", "5min"]

    def on_start(self, ctx):
        self.log = []
        self.fvg = FVGDetector()
        self.ms = MarketStructure(swing_left=2)
        self.sw = SwingDetector(3)
        self.liq = SweepDetector(reclaim_bars=2)
        self.asia = SessionRangeTracker("asia")

    def on_bar(self, ctx):
        b = ctx.bars
        assert len(b) == ctx.i + 1
        assert b.time[-1] == ctx.time
        with pytest.raises(IndexError):
            _ = b.close[ctx.i + 1]
        m5 = ctx.tf("5min")
        if len(m5):
            assert m5.time[-1] + pd.Timedelta("5min") <= ctx.close_time
        bar = Bar.last(b)
        g = self.fvg.update(bar)
        br = self.ms.update(bar)
        for s in self.sw.update(bar):
            self.liq.add_level(s.price, s.kind, "swing")
        sw = self.liq.update(bar)
        self.asia.update(bar)
        self.log.append((ctx.i, b.close[-1], len(m5), m5.close[-1] if len(m5) else None,
                         len(g), len(br), len(sw), round(ctx.equity, 6)))
        if ctx.is_flat and not ctx.pending_orders:
            if br and br[0].direction == "bullish":
                ctx.buy(stop_loss=b.low[-1] - 5, take_profit=b.close[-1] + 5)
            elif g and g[0].direction == "bear":
                ctx.sell(limit=g[0].bottom, stop_loss=g[0].top + 3, take_profit=g[0].bottom - 4, good_for_bars=20)


@pytest.fixture(scope="module")
def data():
    fine = make_synthetic_bars(start="2024-01-02 13:00", periods=4 * 3600, freq="1s", seed=11)
    return fine, resample_bars(fine, "15s")


@pytest.mark.parametrize("cut", [137, 401, 800])
def test_future_garbage_does_not_change_the_past(data, cut):
    _, bars = data
    cfg = BacktestConfig(symbol="NQ", bar_interval="15s")
    s1, s2 = Recorder(), Recorder()
    r1 = Backtest(s1, bars, cfg).run()
    r2 = Backtest(s2, scramble_after(bars, cut), cfg).run()
    assert s1.log[:cut] == s2.log[:cut]
    cut_time = bars.index[cut]
    done1 = r1.trades[r1.trades.exit_time < cut_time]
    done2 = r2.trades[r2.trades.exit_time < cut_time]
    assert len(done1) > 0
    pd.testing.assert_frame_equal(done1.reset_index(drop=True), done2.reset_index(drop=True))
    pd.testing.assert_series_equal(r1.equity.iloc[:cut], r2.equity.iloc[:cut])


def test_future_garbage_with_1s_replay(data):
    fine, bars = data
    cut = 500
    cut_time = bars.index[cut]
    fine2 = fine.copy()
    later = fine2.index >= cut_time
    fine2.loc[later, ["open", "high", "low", "close"]] = 99999.0
    cfg = BacktestConfig(symbol="NQ", bar_interval="15s")
    s1, s2 = Recorder(), Recorder()
    r1 = Backtest(s1, bars, cfg, fine_bars=fine).run()
    r2 = Backtest(s2, scramble_after(bars, cut), cfg, fine_bars=fine2).run()
    assert s1.log[:cut] == s2.log[:cut]
    d1 = r1.trades[r1.trades.exit_time < cut_time].reset_index(drop=True)
    d2 = r2.trades[r2.trades.exit_time < cut_time].reset_index(drop=True)
    pd.testing.assert_frame_equal(d1, d2)


def test_example_strategy_no_lookahead(data):
    _, bars = data
    cfg = BacktestConfig(symbol="NQ", bar_interval="15s")
    strat = dict(lookback=10, window="rth")
    r1 = Backtest(SimpleBreakout(**strat), bars, cfg).run()
    cut = 600
    r2 = Backtest(SimpleBreakout(**strat), scramble_after(bars, cut), cfg).run()
    t = bars.index[cut]
    a = r1.trades[r1.trades.exit_time < t].reset_index(drop=True)
    b = r2.trades[r2.trades.exit_time < t].reset_index(drop=True)
    assert len(a) > 0
    pd.testing.assert_frame_equal(a, b)


def test_bar_arrays_are_read_only(data):
    _, bars = data

    class Vandal(Strategy):
        params = {}

        def on_bar(self, ctx):
            ctx.bars.close[-1] = 0.0

    with pytest.raises(ValueError):
        Backtest(Vandal(), bars.iloc[:5], BacktestConfig(bar_interval="15s")).run()


def test_higher_timeframe_bar_appears_only_after_it_closes():
    fine = make_synthetic_bars(start="2024-01-02 14:30", periods=1200, freq="1s")
    bars = resample_bars(fine, "15s")
    seen = []

    class Watch(Strategy):
        params = {}
        timeframes = ["1min"]

        def on_bar(self, ctx):
            m = ctx.tf("1min")
            seen.append((ctx.close_time, len(m), m.time[-1] if len(m) else None))

    Backtest(Watch(), bars, BacktestConfig(bar_interval="15s")).run()
    for close_time, n, last in seen:
        assert n == (close_time - bars.index[0]) // pd.Timedelta("1min")
        if last is not None:
            assert last + pd.Timedelta("1min") <= close_time


@pytest.mark.parametrize("make", [
    lambda: SwingDetector(3), lambda: FVGDetector(), lambda: MarketStructure(2),
    lambda: SessionRangeTracker("ny_am"),
])
def test_detectors_are_prefix_stable(data, make):
    """Events found on the first k bars are exactly the events found on all bars with known_at < k."""
    _, bars = data
    full = run_detector(make(), bars)
    k = 700
    part = run_detector(make(), bars.iloc[:k])
    known = lambda e: getattr(e, "known_at")
    full_k = [e for e in full if known(e) < k]
    assert [(type(e).__name__, known(e)) for e in part] == [(type(e).__name__, known(e)) for e in full_k]


def test_swing_known_at_is_after_right_bars(data):
    _, bars = data
    for s in run_detector(SwingDetector(left=2, right=4), bars):
        assert s.known_at == s.index + 4
