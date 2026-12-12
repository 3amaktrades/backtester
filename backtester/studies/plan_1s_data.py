"""1-second price data for the daily gap plan's trades only (NQ + ES, each trade's entry -> 4 PM ET).

  python -m backtester.studies.plan_1s_data quote                   free: lists the windows and their price
  python -m backtester.studies.plan_1s_data download --max-cost 55  PAID: buys and saves them (Databento credit)

The download refuses to start if the saved quote is above --max-cost or incomplete, saves one file per window, and
skips windows already on disk, so running it again only fetches what is missing.
Depends only on the plan's trade list and the Databento loader.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from backtester.data.databento_loader import _client, _retry

TRADES = Path("results/es_ym_daily_fvg/nq_and_es/either_index/flat_by_4pm/trades_picked_plan_2.csv")
QUOTE = Path("results/data_quotes/plan_1s_windows.csv")
DATA = Path("data/raw/plan_1s")
KW = {"dataset": "GLBX.MDP3", "stype_in": "continuous", "schema": "ohlcv-1s"}


def client():
    key = os.environ.get("DATABENTO_API_KEY")
    if not key and os.name == "nt":    # terminals opened before the key was saved do not see it
        key = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "[Environment]::GetEnvironmentVariable('DATABENTO_API_KEY','User')"],
                             capture_output=True, text=True).stdout.strip()
    return _client(key or None)


def windows() -> pd.DataFrame:
    T = pd.read_csv(TRADES, parse_dates=["entry_time", "exit_time"])
    T["end"] = (T.entry_time + pd.Timedelta(hours=6)).dt.normalize() + pd.Timedelta(hours=16)
    assert (T.exit_time < T.end).all() and (T.entry_time < T.end).all()
    rows = []
    for m, g in T.sort_values("entry_time").groupby("market"):
        cur = None
        for a, b in zip(g.entry_time, g.end):
            if cur and a <= cur[2]:
                cur[2] = max(cur[2], b)
            else:
                cur = [m, a, b]
                rows.append(cur)
    W = pd.DataFrame(rows, columns=["market", "start_ny", "end_ny"])
    for c in ("start", "end"):
        W[c + "_utc"] = W[c + "_ny"].dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    W["file"] = [f"{m}_{s:%Y%m%d_%H%M}.parquet" for m, s in zip(W.market, W.start_utc)]
    assert W.file.is_unique
    return W


def quote(W=None, path=QUOTE):
    cl, W = client(), (windows() if W is None else W)

    def one(r):
        return float(_retry(lambda: cl.metadata.get_cost(symbols=[f"{r.market}.v.0"], start=r.start_utc.isoformat(),
                                                         end=r.end_utc.isoformat(), **KW)))
    with ThreadPoolExecutor(4) as ex:
        W["usd"] = list(ex.map(one, W.itertuples()))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    W.to_csv(path, index=False)
    print(f"{len(W)} windows, quoted total ${W.usd.sum():.2f}  (nothing bought)")


def download(max_cost: float, W=None, path=QUOTE, data=DATA):
    W = windows() if W is None else W
    if not Path(path).exists():
        raise SystemExit("No saved quote. Run the quote step first.")
    Q = pd.read_csv(path)
    W = W.merge(Q[["file", "end_utc", "usd"]].assign(end_utc=lambda x: pd.to_datetime(x.end_utc, utc=True)),
                on=["file", "end_utc"], how="left")
    if W.usd.isna().any():
        raise SystemExit("The trade list changed since the quote. Run the quote step again.")
    data.mkdir(parents=True, exist_ok=True)
    todo = W[[not (data / f).exists() for f in W.file]]
    if W.usd.sum() > max_cost:
        raise SystemExit(f"Quoted ${W.usd.sum():.2f} is above the ${max_cost:.2f} limit. Nothing bought.")
    print(f"{len(todo)} of {len(W)} windows to download, quoted ${todo.usd.sum():.2f} (limit ${max_cost:.2f})", flush=True)
    cl, spent = client(), 0.0
    for n, r in enumerate(todo.itertuples(), 1):
        for attempt in range(3):
            if spent + r.usd > max_cost:
                raise SystemExit(f"Stopped at the ${max_cost:.2f} limit.")
            spent += r.usd                                    # counts retries too, so the limit is never passed
            try:
                df = cl.timeseries.get_range(symbols=[f"{r.market}.v.0"], start=r.start_utc.isoformat(),
                                             end=r.end_utc.isoformat(), **KW).to_df()
                break
            except Exception as e:                            # noqa: BLE001
                if attempt == 2 or getattr(e, "http_status", 500) in (400, 401, 402, 403, 422):
                    raise
                time.sleep(5 * (attempt + 1))
        if df.empty:
            raise SystemExit(f"{r.file}: no data came back. Stopped.")
        tmp = data / (r.file + ".tmp")
        df[["open", "high", "low", "close", "volume", "instrument_id"]].to_parquet(tmp)
        tmp.replace(data / r.file)
        if n % 10 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)} done, about ${spent:.2f} used", flush=True)
    print("All windows are on disk. Tell Claude it is done.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["quote", "download"])
    ap.add_argument("--max-cost", type=float)
    a = ap.parse_args()
    if a.cmd == "quote":
        quote()
    elif a.max_cost is None:
        raise SystemExit("--max-cost is required")
    else:
        download(a.max_cost)
