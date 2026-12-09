"""Download NQ/ES bars from Databento, with a mandatory cost check.

Safety rules baked in:
  * The API key is read from the DATABENTO_API_KEY environment variable only.
    It is never printed, logged, or written to disk by this code.
  * Every download first asks Databento for the exact price (free). Nothing is
    downloaded unless you confirm, or you pass max_cost and the quote is under it.
  * Raw data is cached in data/raw so you never pay twice for the same request.

Typical use (from a terminal):
    python -m backtester download --symbols NQ ES --schema ohlcv-1s --start 2021-01-01 --end 2026-01-01
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from backtester.data.store import normalize_bars, save_bars

DATASET = "GLBX.MDP3"  # CME Globex
DEFAULT_DIR = Path("data")


class CostNotApproved(RuntimeError):
    pass


def _retry(fn, *, attempts: int = 5, wait: float = 2.0):
    """Call fn(), retrying dropped connections with backoff (2s, 4s, 8s, ...)."""
    for i in range(attempts):
        try:
            return fn()
        except (ConnectionError, OSError, TimeoutError) as e:
            err = e
        except Exception as e:  # requests/databento wrap resets in their own types
            text = f"{type(e).__name__} {e}".lower()
            # dropped connections, and Databento's own server hiccups (5xx, e.g. 504 gateway timeout)
            if not any(w in text for w in ("connection", "bentoservererror", "timed out", "timeout")):
                raise
            err = e
        if i < attempts - 1:
            time.sleep(wait * 2 ** i)
    raise err


def continuous_symbol(root: str, roll: str = "v", rank: int = 0) -> str:
    """'NQ' -> 'NQ.v.0' (front month by volume). roll: v=volume, c=calendar, n=open interest."""
    return root if "." in root else f"{root.upper()}.{roll}.{rank}"


def _client(key: str | None = None):
    try:
        import databento as db
    except ImportError as e:  # pragma: no cover
        raise ImportError("Install the Databento client: pip install databento") from e
    key = key or os.environ.get("DATABENTO_API_KEY")
    if not key:
        raise RuntimeError(
            "DATABENTO_API_KEY is not set. Save your key as an environment variable "
            "on your computer (never paste it into code or chat)."
        )
    return db.Historical(key)


@dataclass
class DownloadRequest:
    symbols: Sequence[str]
    schema: str = "ohlcv-1s"
    start: str = "2021-01-01"
    end: str = "2026-01-01"
    roll: str = "v"

    @property
    def db_symbols(self) -> list[str]:
        return [continuous_symbol(s, self.roll) for s in self.symbols]

    def months(self) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
        """Split [start, end) into calendar-month chunks (keeps memory low, makes resuming easy)."""
        start, end = pd.Timestamp(self.start), pd.Timestamp(self.end)
        edges = [start] + [t for t in pd.date_range(start, end, freq="MS") if start < t < end] + [end]
        return list(zip(edges[:-1], edges[1:]))

    def symbol_dir(self, symbol: str, base: Path = DEFAULT_DIR) -> Path:
        return Path(base) / "raw" / f"{continuous_symbol(symbol, self.roll)}_{self.schema}"

    def chunk_path(self, symbol: str, a: pd.Timestamp, b: pd.Timestamp, base: Path = DEFAULT_DIR) -> Path:
        return self.symbol_dir(symbol, base) / f"{a:%Y%m%d}_{b:%Y%m%d}.parquet"


def estimate_cost(req: DownloadRequest, client=None) -> float:
    """Free quote from Databento, in USD, for the whole request."""
    client = client or _client()
    return float(_retry(lambda: client.metadata.get_cost(
        dataset=DATASET, symbols=req.db_symbols, schema=req.schema,
        stype_in="continuous", start=req.start, end=req.end,
    )))


def download(
    req: DownloadRequest,
    *,
    max_cost: float | None = None,
    confirm: Callable[[float], bool] | None = None,
    client=None,
    base_dir: Path = DEFAULT_DIR,
) -> dict[str, Path]:
    """Download bars month by month into data/raw/<symbol>_<schema>/.

    Returns {symbol: folder}. Months already on disk are skipped (never paid twice).
    Approval: the quote must be <= max_cost, or confirm(cost) must return True.
    With neither given, nothing is bought (CostNotApproved is raised).
    """
    base_dir = Path(base_dir)
    todo = [(s, a, b) for s in req.symbols for a, b in req.months()
            if not req.chunk_path(s, a, b, base_dir).exists()]
    dirs = {s: req.symbol_dir(s, base_dir) for s in req.symbols}
    if not todo:
        return dirs
    client = client or _client()
    # One quote per symbol over the span of its missing months (fewer API calls).
    cost = 0.0
    for s in req.symbols:
        mine = [(a, b) for t, a, b in todo if t == s]
        if mine:
            cost += estimate_cost(DownloadRequest(
                [s], req.schema, str(mine[0][0].date()), str(mine[-1][1].date()), req.roll), client)
    approved = cost == 0.0 or (max_cost is not None and cost <= max_cost) or (confirm is not None and confirm(cost))
    if not approved:
        raise CostNotApproved(f"Databento quote is ${cost:,.2f}; not approved, nothing downloaded.")
    for s, a, b in todo:
        store = _retry(lambda: client.timeseries.get_range(
            dataset=DATASET, symbols=[continuous_symbol(s, req.roll)], schema=req.schema,
            stype_in="continuous", start=str(a.date()), end=str(b.date()),
        ))
        df = store.to_df()
        path = req.chunk_path(s, a, b, base_dir)
        if df.empty:
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(columns=["open", "high", "low", "close", "volume"]).to_parquet(path)
            continue
        save_bars(normalize_bars(df), path)
    return dirs


def build_bars(raw_dir: str | Path, interval: str, out_path: str | Path) -> Path:
    """Aggregate downloaded raw chunks (e.g. 1s) into one file of bigger bars (e.g. 15s).

    Works month by month so memory stays small.
    """
    from backtester.data.resample import resample_bars
    parts = []
    for p in sorted(Path(raw_dir).glob("*.parquet")):
        df = pd.read_parquet(p)
        if df.empty:
            continue
        parts.append(resample_bars(normalize_bars(df), interval))
    if not parts:
        raise FileNotFoundError(f"no data in {raw_dir}")
    out = pd.concat(parts).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return save_bars(out, out_path)
