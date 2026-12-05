"""Turn a BacktestResult into files you can open: CSVs, JSON and an HTML report."""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

_LABELS = [
    ("trades", "Trades", "{:.0f}"),
    ("net_pnl", "Net P&L", "${:,.2f}"),
    ("return_pct", "Return", "{:.2f}%"),
    ("win_rate_pct", "Win rate", "{:.1f}%"),
    ("profit_factor", "Profit factor", "{:.2f}"),
    ("expectancy", "Expectancy per trade", "${:,.2f}"),
    ("avg_r", "Average R", "{:.2f}R"),
    ("total_r", "Total R", "{:.1f}R"),
    ("avg_win", "Average win", "${:,.2f}"),
    ("avg_loss", "Average loss", "${:,.2f}"),
    ("payoff_ratio", "Avg win / avg loss", "{:.2f}"),
    ("max_drawdown", "Max drawdown", "${:,.2f}"),
    ("max_drawdown_pct", "Max drawdown %", "{:.2f}%"),
    ("sharpe", "Sharpe (daily, annualized)", "{:.2f}"),
    ("sortino", "Sortino", "{:.2f}"),
    ("max_consecutive_losses", "Longest losing streak", "{:.0f}"),
    ("total_commission", "Commissions paid", "${:,.2f}"),
    ("ambiguous_trades", "Trades where stop-first was assumed", "{:.0f}"),
    ("ambiguous_resolved_with_fine_data", "Same-bar stop/target settled with 1s data", "{:.0f}"),
    ("forced_roll_exits", "Exits forced by contract roll", "{:.0f}"),
    ("forced_time_exits", "Exits forced by end-of-day time", "{:.0f}"),
]


def _fmt(v, f):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if isinstance(v, float) and math.isinf(v):
        return "inf"
    return f.format(v)


def format_stats(stats: dict, title: str = "") -> str:
    lines = [title, "-" * max(20, len(title))] if title else []
    for k, label, f in _LABELS:
        if k in stats:
            lines.append(f"{label:<44}{_fmt(stats[k], f)}")
    if stats.get("exit_reasons"):
        lines.append(f"{'Exit reasons':<44}{stats['exit_reasons']}")
    return "\n".join(lines)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (pd.Timestamp,)):
        return o.isoformat()
    return str(o)


def _svg_equity(eq: pd.Series, width=900, height=260) -> str:
    if eq.empty:
        return ""
    # downsample for size
    step = max(1, len(eq) // 2000)
    e = eq.iloc[::step]
    y = e.to_numpy(float)
    lo, hi = float(y.min()), float(y.max())
    span = hi - lo or 1.0
    xs = np.linspace(10, width - 10, len(y))
    ys = height - 20 - (y - lo) / span * (height - 40)
    pts = " ".join(f"{x:.1f},{v:.1f}" for x, v in zip(xs, ys))
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="Equity curve">'
            f'<rect width="100%" height="100%" fill="#fafafa"/>'
            f'<polyline fill="none" stroke="#2563eb" stroke-width="1.5" points="{pts}"/>'
            f'<text x="12" y="16" font-size="12" fill="#555">${hi:,.0f}</text>'
            f'<text x="12" y="{height - 6}" font-size="12" fill="#555">${lo:,.0f}</text></svg>')


def save_result(result, out_dir) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result.trades.to_csv(out / "trades.csv", index=False)
    result.equity.to_frame().to_csv(out / "equity.csv")
    meta = {"strategy": result.strategy, "params": result.params, "config": result.config, "stats": result.stats}
    (out / "stats.json").write_text(json.dumps(meta, indent=2, default=_json_default))
    (out / "summary.txt").write_text(result.summary() + "\n")

    rows = "".join(f"<tr><td>{html.escape(label)}</td><td>{html.escape(_fmt(result.stats.get(k), f))}</td></tr>"
                   for k, label, f in _LABELS if k in result.stats)
    trades_html = result.trades.tail(200).to_html(index=False, float_format=lambda v: f"{v:,.2f}") if len(result.trades) else "<p>No trades.</p>"
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(result.strategy)} backtest</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#111}}
table{{border-collapse:collapse;font-size:13px}}td,th{{border-bottom:1px solid #e5e5e5;padding:4px 10px;text-align:right}}
td:first-child,th:first-child{{text-align:left}}h1{{font-size:22px}}h2{{font-size:17px;margin-top:28px}}</style></head><body>
<h1>{html.escape(result.strategy)}</h1><p>Settings: <code>{html.escape(json.dumps(result.params, default=_json_default))}</code></p>
<h2>Equity curve</h2>{_svg_equity(result.equity)}
<h2>Results</h2><table>{rows}</table>
<h2>Trades (last 200; full list in trades.csv)</h2>{trades_html}
</body></html>"""
    (out / "report.html").write_text(doc)
    return out
