import pandas as pd
import pytest

from backtester.ict import (DailyLevels, FVGDetector, MarketStructure, SessionRangeTracker, SwingDetector,
                            SweepDetector, ote_zone, premium_discount, retracement, run_detector)
from tests.conftest import make_bars


def test_swing_high_and_low():
    rows = [(10, 11, 9, 10), (10, 12, 9.5, 11), (11, 15, 10, 14), (14, 13, 8, 9), (9, 12, 7, 8),
            (8, 9, 7.5, 8.5), (8.5, 10, 8, 9)]
    ev = run_detector(SwingDetector(2), make_bars(rows))
    highs = [e for e in ev if e.kind == "high"]
    lows = [e for e in ev if e.kind == "low"]
    assert [(e.index, e.price, e.known_at) for e in highs] == [(2, 15, 4)]
    assert [(e.index, e.price, e.known_at) for e in lows] == [(4, 7, 6)]


def test_bullish_fvg_and_fills():
    rows = [(100, 101, 99, 100.5),     # c1 high 101
            (100.5, 106, 100.5, 105.5),  # displacement
            (105.5, 107, 103, 106),    # c3 low 103 -> gap [101, 103]
            (106, 106.5, 102.5, 104),  # trades into gap (partial), not CE (102)
            (104, 104.5, 101.75, 102),  # CE hit
            (102, 102, 100.75, 101)]   # through 101 -> full fill
    d = FVGDetector()
    ev = run_detector(d, make_bars(rows))
    g = ev[0]   # (bars 3-5 also form a small bearish gap; not relevant here)
    assert (g.direction, g.bottom, g.top, g.index, g.middle_index) == ("bull", 101, 103, 2, 1)
    assert g.ce == 102
    assert (g.partial_at, g.ce_at, g.full_at) == (3, 4, 5)


def test_bearish_fvg_min_size():
    rows = [(100, 101, 99, 99.5), (99.5, 99.5, 95, 95.5), (95.5, 98.5, 94, 95)]
    assert run_detector(FVGDetector(), make_bars(rows))[0].direction == "bear"
    assert run_detector(FVGDetector(min_size=1.0), make_bars(rows)) == []   # gap is 0.5


def test_sweep_same_bar_and_breakout():
    d = SweepDetector()
    hi = d.add_level(110, "high", "test")
    lo = d.add_level(90, "low", "test")
    rows = [(100, 105, 95, 100), (100, 111, 99, 108), (100, 101, 88, 89)]
    ev = run_detector(d, make_bars(rows))
    assert hi.status == "swept" and ev[0].direction == "bearish" and ev[0].extreme == 111 and ev[0].index == 1
    assert lo.status == "broken" and len(ev) == 1   # closed below the low: a real break, not a sweep


def test_sweep_with_reclaim_window():
    d = SweepDetector(reclaim_bars=2)
    lo = d.add_level(90, "low")
    rows = [(95, 96, 89, 89.5), (89.5, 90, 88, 89), (89, 92, 89, 91)]
    ev = run_detector(d, make_bars(rows))
    assert lo.status == "swept" and ev[0].direction == "bullish" and ev[0].index == 2 and ev[0].extreme == 88


def test_bos_then_mss_with_order_block():
    # up-swing, BOS up, then a sell-off that breaks the last swing low -> MSS down
    rows = [(100, 101, 99, 100), (100, 103, 100, 102), (102, 105, 101, 104),   # swing high 105 @2
            (104, 104, 100, 101), (101, 102, 98, 99),                         # swing low 98 @4
            (99, 101, 98.5, 100.5), (100.5, 102, 99.5, 101),                  # confirms both swings
            (101, 101.5, 100, 100.2),                                         # down-close candle (OB)
            (100.2, 107, 100.2, 106.5),                                       # close > 105 -> BOS up
            (106.5, 107, 104, 104.5), (104.5, 105, 103, 103.5),
            (103.5, 104, 100, 100.5), (100.5, 101, 96, 97)]                   # close < 98 -> MSS down
    ms = MarketStructure(swing_left=2)
    ev = run_detector(ms, make_bars(rows))
    assert [(e.kind, e.direction, e.level, e.index) for e in ev] == [("BOS", "bullish", 105, 8), ("MSS", "bearish", 98, 12)]
    ob = ev[0].order_block
    assert ob.index == 7 and (ob.bottom, ob.top) == (100, 101.5)


def test_session_range_known_only_after_session_ends():
    # NY 09:30-10:00 window; bars every 15 min from 09:00 to 10:30 NY (14:00-15:30 UTC in March after DST? use Jan)
    rows = [(100, 101, 99, 100), (100, 104, 98, 101), (101, 103, 97, 102), (102, 102.5, 101, 102), (102, 110, 90, 100)]
    bars = make_bars(rows, start="2024-01-10 14:15", freq="15min")   # 09:15 .. 10:15 NY (EST)
    from backtester.sessions import window
    tr = SessionRangeTracker(window("test", "09:30", "10:00"))
    ev = run_detector(tr, bars)
    assert len(ev) == 1
    r = ev[0]
    assert (r.high, r.low, r.known_at) == (104, 97, 3)


def test_daily_levels():
    # 2 trading days: 17:00 NY bar belongs to day 1, 18:00 NY bar starts day 2
    idx = pd.DatetimeIndex(["2024-01-10 21:00", "2024-01-10 22:00", "2024-01-10 23:00", "2024-01-11 05:00"], tz="UTC")
    df = pd.DataFrame({"open": [1, 2, 3, 4.0], "high": [10, 12, 5, 6.0], "low": [1, 0.5, 2, 3.0], "close": [2, 3, 4, 5.0]}, index=idx)
    d = DailyLevels()
    ev = run_detector(d, df)
    assert len(ev) == 1 and (d.prev_high, d.prev_low) == (12, 0.5)
    assert d.midnight_open == 4.0   # 05:00 UTC = 00:00 NY


def test_premium_discount_and_ote():
    assert premium_discount(160, 100, 200) == "premium"
    assert premium_discount(140, 100, 200) == "discount"
    assert retracement(100, 200, 0.705) == pytest.approx(129.5)
    z = ote_zone(100, 200)
    assert z["top"] == pytest.approx(138) and z["bottom"] == pytest.approx(121) and z["sweet"] == pytest.approx(129.5)
    z = ote_zone(200, 100)    # down-leg: retrace upward
    assert z["bottom"] == pytest.approx(162) and z["top"] == pytest.approx(179)
