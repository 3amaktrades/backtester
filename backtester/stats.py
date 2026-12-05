"""Performance statistics from a trade list and an equity curve."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from backtester import sessions


def max_drawdown(equity: pd.Series) -> tuple[float, float]:
    """(max drawdown in $, as % of the running peak). Both reported as positive numbers."""
    if equity.empty:
        return 0.0, 0.0
    peak = equity.cummax()
    dd = peak - equity
    pct = (dd / peak).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return float(dd.max()), float(pct.max() * 100)


def _streak(wins: np.ndarray, value: bool) -> int:
    best = cur = 0
    for w in wins:
        cur = cur + 1 if w == value else 0
        best = max(best, cur)
    return best


def daily_pnl(equity: pd.Series) -> pd.Series:
    """P&L per CME trading day (days with no bars are skipped)."""
    if equity.empty:
        return equity
    day = sessions.trading_day(equity.index)
    last = equity.groupby(np.asarray(day)).last()
    return last.diff().fillna(last.iloc[0] - equity.iloc[0] if len(last) else 0.0)


def compute_stats(trades: pd.DataFrame, equity: pd.Series, initial_capital: float) -> dict:
    s: dict = {"initial_capital": initial_capital}
    n = len(trades)
    s["trades"] = n
    final = float(equity.iloc[-1]) if len(equity) else initial_capital
    s["net_pnl"] = final - initial_capital
    s["return_pct"] = s["net_pnl"] / initial_capital * 100
    dd, ddp = max_drawdown(pd.concat([pd.Series([initial_capital]), equity.reset_index(drop=True)]))
    s["max_drawdown"] = dd
    s["max_drawdown_pct"] = ddp
    if n == 0:
        s.update({"win_rate_pct": 0.0, "profit_factor": None, "expectancy": 0.0, "avg_win": 0.0,
                  "avg_loss": 0.0, "sharpe": None})
        return s
    pnl = trades["net_pnl"].to_numpy(float)
    wins, losses = pnl[pnl > 0], pnl[pnl <= 0]
    s["wins"], s["losses"] = int(len(wins)), int(len(losses))
    s["win_rate_pct"] = len(wins) / n * 100
    s["gross_profit"] = float(wins.sum())
    s["gross_loss"] = float(losses.sum())
    s["profit_factor"] = float(wins.sum() / -losses.sum()) if losses.sum() < 0 else (math.inf if len(wins) else None)
    s["expectancy"] = float(pnl.mean())                       # average $ per trade
    s["avg_win"] = float(wins.mean()) if len(wins) else 0.0
    s["avg_loss"] = float(losses.mean()) if len(losses) else 0.0
    s["payoff_ratio"] = float(s["avg_win"] / -s["avg_loss"]) if s["avg_loss"] < 0 else None
    s["largest_win"] = float(pnl.max())
    s["largest_loss"] = float(pnl.min())
    s["max_consecutive_wins"] = _streak(pnl > 0, True)
    s["max_consecutive_losses"] = _streak(pnl > 0, False)
    s["total_commission"] = float(trades["commission"].sum())
    r = trades["r_multiple"].dropna().astype(float) if "r_multiple" in trades else pd.Series(dtype=float)
    s["avg_r"] = float(r.mean()) if len(r) else None
    s["total_r"] = float(r.sum()) if len(r) else None
    s["long_trades"] = int((trades["side"] == "long").sum())
    s["short_trades"] = int((trades["side"] == "short").sum())
    s["avg_bars_held"] = float(trades["bars_held"].mean())
    s["ambiguous_trades"] = int(trades["ambiguous"].sum()) if "ambiguous" in trades else 0
    s["exit_reasons"] = trades["exit_reason"].value_counts().to_dict()

    d = daily_pnl(equity)
    s["trading_days"] = int(len(d))
    if len(d) > 1 and d.std(ddof=1) > 0:
        s["sharpe"] = float(d.mean() / d.std(ddof=1) * math.sqrt(252))
        downside = d[d < 0]
        s["sortino"] = float(d.mean() / downside.std(ddof=1) * math.sqrt(252)) if len(downside) > 1 and downside.std(ddof=1) > 0 else None
    else:
        s["sharpe"] = None
        s["sortino"] = None
    return s
