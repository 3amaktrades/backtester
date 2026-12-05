"""Build bigger bars from smaller ones (1s -> 15s, 1m -> 5m, ...).

Buckets are clock-aligned (a 15s bar covers :00-:14, :15-:29, ...). Seconds
with no trades have no source bar and are simply skipped, so a bucket with no
source bars produces no output bar (we never invent flat bars).
"""
from __future__ import annotations

import pandas as pd

_ALIASES = {"s": "s", "sec": "s", "m": "min", "min": "min", "h": "h", "hr": "h", "d": "D"}


def parse_interval(interval: str | pd.Timedelta) -> pd.Timedelta:
    """'15s', '1m', '5min', '1h', '1d' -> Timedelta."""
    if isinstance(interval, pd.Timedelta):
        return interval
    s = str(interval).strip().lower()
    num = "".join(ch for ch in s if ch.isdigit()) or "1"
    unit = s[len(num):] if s.startswith(num) else s.lstrip("0123456789")
    unit = _ALIASES.get(unit, unit)
    return pd.Timedelta(f"{num}{unit}")


def resample_bars(bars: pd.DataFrame, interval: str | pd.Timedelta, origin: str = "epoch") -> pd.DataFrame:
    """Aggregate OHLCV bars into `interval` buckets labelled by bucket open time.

    If an `instrument_id` column is present (continuous contracts), buckets are
    also split by contract so a bar never mixes prices from two contracts.
    Daily bars use the CME trading day (18:00 New York to 18:00 New York).
    """
    td = parse_interval(interval)
    if bars.empty:
        return bars.copy()
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    extra = [c for c in ("instrument_id", "symbol") if c in bars.columns]
    for c in extra:
        agg[c] = "last"

    if td >= pd.Timedelta("1D"):
        from backtester.sessions import trading_day
        keys = trading_day(bars.index)
        grouped = bars.groupby(keys)
        out = grouped.agg(agg)
        out.index = pd.DatetimeIndex([bars.index[grouped.indices[k][0]] for k in out.index], name=bars.index.name)
        return out

    bucket = bars.index.floor(td) if origin == "epoch" else bars.index
    keys = [bucket]
    if "instrument_id" in bars.columns:
        keys.append(bars["instrument_id"].to_numpy())
    out = bars.groupby(keys, sort=True).agg({k: v for k, v in agg.items() if k != "instrument_id"} if "instrument_id" in bars.columns else agg)
    if "instrument_id" in bars.columns:
        out = out.reset_index(level=1).rename(columns={"level_1": "instrument_id"})
        cols = ["open", "high", "low", "close", "volume", "instrument_id"] + (["symbol"] if "symbol" in bars.columns else [])
        out = out[cols]
    out.index.name = bars.index.name or "ts_event"
    out = out[~out.index.duplicated(keep="last")] if out.index.has_duplicates else out
    return out
