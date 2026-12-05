"""Command line entry point.

    python -m backtester run configs/example.toml            # run a backtest from a config file
    python -m backtester run configs/example.toml --synthetic  # same, on fake data (no account needed)
    python -m backtester cost --symbols NQ ES --schema ohlcv-1s --start 2021-01-01 --end 2026-01-01
    python -m backtester download --symbols NQ ES --schema ohlcv-1s --start 2021-01-01 --end 2026-01-01
    python -m backtester build-bars data/raw/NQ.v.0_ohlcv-1s 15s data/bars/NQ_15s.parquet
"""
from __future__ import annotations

import argparse
import itertools
import sys
import tomllib
from pathlib import Path

import pandas as pd


def _load_config(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def _bt_config(cfg: dict):
    from backtester.engine.engine import BacktestConfig, CostModel
    bt = dict(cfg.get("backtest", {}))
    costs = CostModel(**cfg.get("costs", {}))
    return BacktestConfig(costs=costs, **bt)


def run_from_config(cfg: dict, synthetic: bool = False, out_dir: str | None = None, quiet: bool = False):
    from backtester.data.store import load_bars
    from backtester.data.synthetic import make_synthetic_bars
    from backtester.data.resample import resample_bars
    from backtester.engine.engine import Backtest
    from backtester.engine.strategy import load_strategy

    data = cfg.get("data", {})
    btc = _bt_config(cfg)
    if synthetic:
        fine = make_synthetic_bars(start="2024-01-02 13:00", periods=6 * 3600 * 5, freq="1s")
        bars = resample_bars(fine, btc.bar_interval)
    else:
        bars = load_bars(data["bars"], data.get("start"), data.get("end"))
        fine = load_bars(data["fine_bars"], data.get("start"), data.get("end")) if data.get("fine_bars") else None

    scfg = cfg["strategy"]
    cls = load_strategy(scfg["class"])
    base_params = dict(scfg.get("params", {}))
    sweep = cfg.get("sweep", {})
    combos = [dict(zip(sweep, vals)) for vals in itertools.product(*sweep.values())] if sweep else [{}]

    out_base = Path(out_dir or cfg.get("output", {}).get("dir", "results/run"))
    rows, results = [], []
    for k, combo in enumerate(combos):
        params = {**base_params, **combo}
        res = Backtest(cls(**params), bars, btc, fine_bars=fine).run()
        results.append(res)
        target = out_base if len(combos) == 1 else out_base / ("run_" + "_".join(f"{a}-{b}" for a, b in combo.items()))
        res.save(target)
        if not quiet:
            print(res.summary(), "\n")
        s = res.stats
        rows.append({**combo, "trades": s["trades"], "net_pnl": s["net_pnl"], "win_rate_pct": s.get("win_rate_pct"),
                     "profit_factor": s.get("profit_factor"), "max_drawdown": s["max_drawdown"], "sharpe": s.get("sharpe")})
    if len(combos) > 1:
        table = pd.DataFrame(rows).sort_values("net_pnl", ascending=False)
        out_base.mkdir(parents=True, exist_ok=True)
        table.to_csv(out_base / "sweep.csv", index=False)
        if not quiet:
            print(table.to_string(index=False))
    if not quiet:
        print(f"Results written to {out_base}/")
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="backtester")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run a backtest from a TOML config")
    r.add_argument("config")
    r.add_argument("--synthetic", action="store_true", help="use generated data instead of real data")
    r.add_argument("--out", help="output folder (overrides the config)")

    for name in ("cost", "download"):
        d = sub.add_parser(name, help=("free price quote" if name == "cost" else "download data") + " from Databento")
        d.add_argument("--symbols", nargs="+", default=["NQ", "ES"])
        d.add_argument("--schema", default="ohlcv-1s")
        d.add_argument("--start", required=True)
        d.add_argument("--end", required=True)
        d.add_argument("--roll", default="v", help="v=volume (default), c=calendar, n=open interest")
        if name == "download":
            d.add_argument("--max-cost", type=float, default=None,
                           help="auto-approve if the quote is at or below this many dollars")
            d.add_argument("--data-dir", default="data")

    b = sub.add_parser("build-bars", help="aggregate downloaded bars into a bigger interval")
    b.add_argument("raw_dir")
    b.add_argument("interval")
    b.add_argument("out")

    a = ap.parse_args(argv)
    if a.cmd == "run":
        run_from_config(_load_config(a.config), synthetic=a.synthetic, out_dir=a.out)
    elif a.cmd in ("cost", "download"):
        from backtester.data import databento_loader as dl
        req = dl.DownloadRequest(a.symbols, a.schema, a.start, a.end, a.roll)
        if a.cmd == "cost":
            print(f"Databento quote for {req.db_symbols} {a.schema} {a.start} -> {a.end}: ${dl.estimate_cost(req):,.2f}")
        else:
            def ask(cost: float) -> bool:
                ans = input(f"Databento will charge about ${cost:,.2f}. Download? [y/N] ")
                return ans.strip().lower() in ("y", "yes")
            try:
                dirs = dl.download(req, max_cost=a.max_cost, confirm=ask, base_dir=Path(a.data_dir))
            except dl.CostNotApproved as e:
                print(e)
                return 1
            for s, p in dirs.items():
                print(f"{s}: {p}")
    elif a.cmd == "build-bars":
        from backtester.data.databento_loader import build_bars
        print(build_bars(a.raw_dir, a.interval, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
