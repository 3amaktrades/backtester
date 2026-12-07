import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.studies.daily_fvg_first_touch import build_daily, detect_daily_fvgs, first_touch


def _bars(day_specs, start="2024-01-01 23:00"):
    """day_specs: list of (low, high, instrument_id) per trading day; 3 bars per day."""
    rows, idx = [], []
    t0 = pd.Timestamp(start, tz="UTC")  # 18:00 New York
    for d, (lo, hi, iid) in enumerate(day_specs):
        base = t0 + pd.Timedelta(days=d)
        for m, (o, h, l, c) in enumerate([(lo, lo, lo, lo), (lo, hi, lo, hi), (hi, hi, hi, hi)]):
            idx.append(base + pd.Timedelta(minutes=m))
            rows.append((o, h, l, c, 1, iid))
    return pd.DataFrame(rows, index=pd.DatetimeIndex(idx, name="ts_event"),
                        columns=["open", "high", "low", "close", "volume", "instrument_id"])


def test_back_adjust_removes_roll_jump():
    b = _bars([(100, 101, 1), (100, 101, 1), (200, 201, 2)])

    adj, off = back_adjust(b)
    assert off.iloc[0] == adj["open"].iloc[6] - b["close"].iloc[5]
    assert adj["close"].iloc[-1] == b["close"].iloc[-1]  # newest contract keeps real prices


def test_fake_gap_from_roll_is_not_detected():
    raw = _bars([(0, 1, 9), (100, 101, 1), (100, 101, 1), (200, 201, 2), (200, 201, 2)])
    assert len(detect_daily_fvgs(build_daily(raw))) >= 1  # raw: fake bullish gap at the roll
    adj, _ = back_adjust(raw)
    assert len(detect_daily_fvgs(build_daily(adj))) == 0


def test_touch_search_starts_after_candle3_closes():
    # day0 dropped (partial); c1 day1 high 10, c2 day2, c3 day3 low 20 -> bull gap 10..20
    raw = _bars([(0, 1, 1), (5, 10, 1), (8, 30, 1), (20, 25, 1), (15, 25, 1)])
    adj, off = back_adjust(raw)
    daily = build_daily(adj)
    f = detect_daily_fvgs(daily)
    assert len(f) == 1 and f.direction.iat[0] == "bullish"
    out = first_touch(raw, adj, off, daily, f)
    assert out.touched.iat[0] and out.trading_days_to_touch.iat[0] == 1


def test_reaction_scan_measures_depth_before_reaction():
    from backtester.studies.daily_fvg_touch_reaction import _scan_reaction
    # gap top at 100: tap to 98, dip to 90, then bounce to 141 (+51 from 90)
    L = np.array([110, 98, 90, 95, 100], dtype=float)
    H = np.array([112, 105, 99, 120, 141], dtype=float)
    rb, deepest, amb = _scan_reaction(L, H, 1, 4, 50)
    assert rb == 4 and deepest == 90 and not amb
    rb, deepest, _ = _scan_reaction(L, H, 1, 4, 100)
    assert rb is None and deepest == 90


def test_ict_models_fvg_mss_on_synthetic_bars():
    import numpy as np
    from backtester.studies.daily_fvg_ict_models import signals_for_slice
    # bars before the tap make a swing high at index 2; tap at 4 runs down to the low at 5,
    # then a bullish FVG (low[8] > high[6]) and a close above the swing high (MSS) at 8.
    H = np.array([105, 106, 110, 107, 104, 101, 103, 106, 112, 113], float)
    L = np.array([100, 101, 105, 103, 99, 95, 98, 102, 107, 109], float)
    O = np.array([101, 102, 109, 106, 103, 100, 99, 103, 107, 110], float)
    C = np.array([104, 105, 106, 104, 100, 98, 102, 105, 111, 112], float)
    mod = np.arange(len(H)) + 1000
    sig = signals_for_slice(O, H, L, C, p0=4, pend=9, mod=mod)
    assert sig["MSS"][0] == 8 and sig["MSS"][1] == "market"
    k, kind, price, _ = sig["FVG"]
    assert kind == "limit" and price == L[k] and L[k] > H[k - 2] and k > 4
    # no signal may be dated at or before the tap bar
    assert all(v[0] > 4 for v in sig.values())


def test_final_report_helpers():
    import numpy as np
    import pandas as pd
    from backtester.studies.daily_fvg_final_reports import deflated_sharpe, one_position, _streaks
    assert _streaks([1, 1, -1, -1, -1, 0, 1]) == (2, 3)
    # same Sharpe looks worse when it is the best of many trials
    assert deflated_sharpe(0.2, 200, 0.0, 3.0, 0.01, 10) > deflated_sharpe(0.2, 200, 0.0, 3.0, 0.01, 1000)
    t = pd.DataFrame({"entry_time": pd.to_datetime(["2024-01-01 10:00", "2024-01-01 11:00", "2024-01-02 10:00"]),
                      "exit_time": pd.to_datetime(["2024-01-01 12:00", "2024-01-01 13:00", "2024-01-02 11:00"])})
    assert len(one_position(t)) == 2       # the 11:00 trade overlaps the open 10:00 trade
