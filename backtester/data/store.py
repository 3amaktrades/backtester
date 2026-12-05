"""Read/write bars as Parquet (fast, compact, keeps the UTC timestamps)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED = ["open", "high", "low", "close"]


def normalize_bars(df: pd.DataFrame) -> pd.DataFrame:
    """Make any OHLCV frame match the package conventions."""
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        for c in ("ts_event", "timestamp", "time", "datetime", "date"):
            if c in df.columns:
                df = df.set_index(c)
                break
    df.index = pd.DatetimeIndex(df.index)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    else:
        df.index = df.index.tz_convert("UTC")
    df.index.name = "ts_event"
    df.columns = [str(c).lower() for c in df.columns]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"bars are missing columns {missing}")
    if "volume" not in df.columns:
        df["volume"] = 0
    keep = ["open", "high", "low", "close", "volume"] + [c for c in ("instrument_id", "symbol") if c in df.columns]
    df = df[keep].sort_index()
    df = df[~df.index.duplicated(keep="last")]
    for c in REQUIRED:
        df[c] = df[c].astype(float)
    return df


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def load_bars(path: str | Path, start=None, end=None) -> pd.DataFrame:
    path = Path(path)
    if path.is_dir():  # folder of monthly chunks from the Databento downloader
        files = sorted(path.glob("*.parquet"))
        frames = [pd.read_parquet(f) for f in files]
        frames = [f for f in frames if not f.empty]
        if not frames:
            raise FileNotFoundError(f"no bars in {path}")
        df = pd.concat(frames)
    elif path.suffix == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_parquet(path)
    df = normalize_bars(df)
    if start is not None:
        df = df[df.index >= _utc(start)]
    if end is not None:
        df = df[df.index < _utc(end)]
    return df


def save_bars(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    normalize_bars(df).to_parquet(path)
    return path
