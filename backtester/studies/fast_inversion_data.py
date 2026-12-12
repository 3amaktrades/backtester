"""1-second price data needed to test 15-second / 30-second inversion entries on the daily gap plan (NQ + ES).

For every overnight first tap of a daily gap on NQ or ES (not only the ones that became trades), BOTH markets are
needed, because the other index may be traded as a follower:
    from 1 hour before the tap (2 hours for taps 18:00-19:00, because of the 17:00-18:00 break)
    to 10 minutes after the plan's own 1-minute inversion entry.
Seconds already on disk (data/raw/plan_1s: each plan trade's entry -> 4 PM) are left out.

  python -m backtester.studies.fast_inversion_data quote                   free: lists the windows and their price
  python -m backtester.studies.fast_inversion_data download --max-cost N   PAID: buys and saves them (run by the user)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from backtester.data.rolls import back_adjust
from backtester.data.store import load_bars
from backtester.studies import daily_fvg_mnq_prop as mp
from backtester.studies import plan_1s_data as p1
from backtester.studies.daily_fvg_first_touch import build_daily
from backtester.studies.daily_fvg_ifvg import build_entries

QUOTE = Path("results/data_quotes/fast_inversion_windows.csv")
DATA = Path("data/raw/plan_1s_taps")
SETUPS = Path("results/es_ym_daily_fvg/nq_and_es/either_index/flat_by_4pm/fast_inversion/setups.csv")
PATHS = {"NQ": "data/raw/NQ.v.0_ohlcv-1m", "ES": "data/raw/ES.v.0_ohlcv-1m"}
TAPS = {"NQ": "results/nq_daily_fvg/1.1_first_touch/fvgs.csv",
        "ES": "results/es_ym_daily_fvg/es_basic_idea/daily_fvgs_and_first_taps.csv"}


def setups() -> pd.DataFrame:
    """Every overnight tap x both markets (kind own / follower), with the 1-minute plan entry (bullish frame)."""
    taps, adjs, dailies, parts = {}, {}, {}, {}
    for m in PATHS:
        adjs[m], _ = back_adjust(load_bars(PATHS[m]))
        dailies[m] = build_daily(adjs[m])
        t = pd.read_csv(TAPS[m])
        t = t[t.touched & t.touch_session.isin(mp.NIGHT)].copy()
        t["touch_time_utc"] = pd.to_datetime(t.touch_time_utc, utc=True)
        t["formation_date"] = pd.to_datetime(t.formation_date).dt.date
        taps[m] = t

    def fills(m, t):
        f, s = build_entries(adjs[m], dailies[m], t, tfs=[1], multi=[])
        f = f[f.level == "A_1m"]
        f = f.assign(entry_utc=adjs[m].index[f.fill_bar.to_numpy()])
        return t[["fvg_id", "direction", "touch_session", "touch_time_utc"]].merge(
            f[["fvg_id", "sgn", "far", "atr", "size_pts", "entry", "entry_utc", "ifvg_top", "ifvg_bot"]], on="fvg_id", how="left")
    for m in PATHS:
        parts[m] = fills(m, taps[m]).assign(market=m, kind="own")
    out = list(parts.values())
    for lead, fol in (("NQ", "ES"), ("ES", "NQ")):
        t = taps[lead].copy()
        fd = adjs[fol].index[adjs[fol].index.searchsorted(pd.DatetimeIndex(t.touch_time_utc))]
        ny = fd.tz_convert("America/New_York").tz_localize(None).normalize()
        dly = dailies[fol]
        t["formation_date"] = [dly.index[dly.index.searchsorted(x, side="right") - 1].date() for x in ny]
        t["touch_time_utc"] = fd
        edge = np.where(t.direction == "bearish", 1e9, -1e9)
        t["top"] = t["bottom"] = edge
        f = fills(fol, t).drop(columns=["far", "size_pts"])
        L = parts[lead].set_index("fvg_id")
        f["leader_gap_atr"] = f.fvg_id.map(L.size_pts / L.atr)
        out.append(f.assign(market=fol, kind="follower"))
    S = pd.concat(out, ignore_index=True).rename(columns={"touch_time_utc": "tap_utc"})
    return S


def windows(S=None, lookback_h=1.0) -> pd.DataFrame:
    S = setups() if S is None else S
    tap_ny = S.tap_utc.dt.tz_convert("America/New_York")
    lb = np.where((tap_ny.dt.hour == 18) & (tap_ny.dt.weekday != 6), np.maximum(lookback_h, 2.0), lookback_h)
    stop = pd.to_datetime(S.entry_utc, utc=True).fillna(S.tap_utc + pd.Timedelta(hours=6)) + pd.Timedelta(minutes=10)
    J = pd.DataFrame({"market": S.market, "a": S.tap_utc - pd.to_timedelta(lb, unit="h"), "b": stop})
    have = p1.windows()
    rows = []
    for m, g in J.sort_values("a").groupby("market"):
        merged = []
        for a, b in zip(g.a, g.b):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        H = have[have.market == m].sort_values("start_utc")
        for a, b in merged:
            for s, e in zip(H.start_utc, H.end_utc):      # cut out the seconds we already own
                if e <= a or s >= b:
                    continue
                if s > a:
                    rows.append((m, a, s))
                a = max(a, e)
            if a < b:
                rows.append((m, a, b))
    W = pd.DataFrame(rows, columns=["market", "start_utc", "end_utc"])
    W["file"] = [f"{m}_{s:%Y%m%d_%H%M}.parquet" for m, s in zip(W.market, W.start_utc)]
    assert W.file.is_unique
    return W


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "quote", "download"])
    ap.add_argument("--max-cost", type=float)
    a = ap.parse_args()
    if a.cmd == "download":
        if a.max_cost is None:
            raise SystemExit("--max-cost is required")
        p1.download(a.max_cost, windows(), QUOTE, DATA)
    else:
        S = setups()
        SETUPS.parent.mkdir(parents=True, exist_ok=True)
        S.to_csv(SETUPS, index=False)
        W = windows(S)
        hrs = (W.end_utc - W.start_utc).dt.total_seconds().sum() / 3600
        print(S.groupby(["market", "kind"]).agg(setups=("fvg_id", "size"), with_1m_entry=("entry", "count")))
        mins = (pd.to_datetime(S.entry_utc, utc=True) - S.tap_utc).dt.total_seconds() / 60
        print("minutes tap -> 1m entry:", mins.describe(percentiles=[.5, .9, .95, .99]).round(1).to_dict())
        print(len(W), "windows,", round(hrs), "hours")
        if a.cmd == "quote":
            p1.quote(W, QUOTE)
