"""The event-driven backtest loop.

For every bar, in time order:
  1. Fill orders that were placed at earlier bar closes, using only THIS bar's
     prices (market orders at its open; limit/stop orders if price reached them;
     stop-loss/take-profit on the open position).
  2. Apply forced exits (contract roll, end-of-day flatten).
  3. Record equity at the bar's close.
  4. Call the strategy's on_bar with history up to and including this bar.

Fill rules (conservative by design):
  * Market orders: next bar's open, plus slippage.
  * Stop orders and stop-losses: at the stop price plus slippage; if the bar
    opens beyond the stop (a gap), at the open plus slippage.
  * Limit orders and take-profits: at the limit price, only if price trades
    THROUGH it (configurable to "touch"); if the bar opens beyond it, at the open.
  * If one bar touches both the stop-loss and the take-profit, we can't know
    which came first. With 1-second data supplied we replay that bar second by
    second; without it (or inside a single second) we assume the stop hit first.
  * A position never survives a contract roll on unadjusted continuous data.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import time
from typing import Optional

import numpy as np
import pandas as pd

from backtester import sessions
from backtester.data.resample import parse_interval, resample_bars
from backtester.data.rolls import roll_boundaries
from backtester.engine.orders import LIMIT, LONG, MARKET, SHORT, STOP, Order, Position, Trade
from backtester.engine.strategy import BarView, Context, Strategy, make_view
from backtester.instruments import Instrument, get_instrument


def _ns(index: pd.DatetimeIndex) -> np.ndarray:
    """int64 nanoseconds since epoch, whatever the index's stored resolution."""
    return index.as_unit("ns").asi8


@dataclass
class CostModel:
    commission_per_side: float = 2.50   # $ per contract per side (set to your broker's all-in rate)
    slippage_ticks: float = 1.0         # ticks of adverse slippage on market and stop fills


@dataclass
class BacktestConfig:
    symbol: str = "NQ"
    bar_interval: str = "15s"            # interval of the bars you pass in
    default_qty: int = 1
    costs: CostModel = field(default_factory=CostModel)
    limit_fill: str = "through"          # "through" (strict) or "touch"
    flatten_on_roll: bool = True
    force_flat_at: Optional[str] = None  # New York time, e.g. "15:55": flatten if still in a trade
    initial_capital: float = 100_000.0

    def to_dict(self) -> dict:
        d = asdict(self)
        return d


class _Broker:
    """Holds all simulation state. Strategies only touch it through Context."""

    def __init__(self, bars: pd.DataFrame, cfg: BacktestConfig, instrument: Instrument,
                 fine: Optional[pd.DataFrame], timeframes: list[str]):
        self.cfg = cfg
        self.instrument = instrument
        self.interval = parse_interval(cfg.bar_interval)
        self.index = bars.index
        self.times = list(bars.index)          # plain list: much faster to index than a DatetimeIndex
        ny = sessions.to_ny(bars.index) if len(bars) else None
        self.ny_minutes = np.asarray(ny.hour * 60 + ny.minute) if ny is not None else np.zeros(0, int)
        self.n = len(bars)
        self.o = bars["open"].to_numpy(float)
        self.h = bars["high"].to_numpy(float)
        self.l = bars["low"].to_numpy(float)
        self.c = bars["close"].to_numpy(float)
        self.view: BarView = make_view(bars)
        self.i = -1

        self.roll_last = roll_boundaries(bars)
        self.new_contract = np.r_[False, self.roll_last[:-1]] if self.n else np.zeros(0, bool)
        days = sessions.trading_day(bars.index) if self.n else pd.DatetimeIndex([])
        self.new_day = np.r_[True, np.asarray(days[1:] != days[:-1])] if self.n else np.zeros(0, bool)
        self.flat_due = self._flat_due_mask(bars.index) if cfg.force_flat_at else np.zeros(self.n, bool)

        # higher timeframes: a bar is visible once base close time >= its close time
        self._htf: dict[str, tuple[BarView, np.ndarray]] = {}
        base_close = _ns(bars.index + self.interval)
        for tf in timeframes:
            td = parse_interval(tf)
            htf = resample_bars(bars, td)
            htf_close = _ns(htf.index + td)
            counts = np.searchsorted(htf_close, base_close, side="right")
            self._htf[tf] = (make_view(htf), counts)

        # optional 1-second bars for intrabar replay
        self.fine = fine
        if fine is not None and len(fine):
            self.f_t = _ns(fine.index)
            self.f_o = fine["open"].to_numpy(float)
            self.f_h = fine["high"].to_numpy(float)
            self.f_l = fine["low"].to_numpy(float)
            self.f_c = fine["close"].to_numpy(float)
            starts = _ns(bars.index)
            self.f_lo = np.searchsorted(self.f_t, starts, side="left")
            self.f_hi = np.searchsorted(self.f_t, starts + self.interval.value, side="left")
        else:
            self.fine = None

        self.orders: list[Order] = []
        self.position: Optional[Position] = None
        self.exit_request: Optional[str] = None
        self.trades: list[Trade] = []
        self.realized = 0.0
        self.equity_now = cfg.initial_capital
        self._next_id = 1
        self._exited_this_segment = False
        self._entry_this_segment = False
        self._pos_ambiguous = False
        self.stats = {"ambiguous_stop_assumed": 0, "ambiguous_resolved_with_fine_data": 0,
                      "bars_replayed_with_fine_data": 0, "forced_roll_exits": 0, "forced_time_exits": 0}
        self.on_trade_closed = None

    # ------------------------------------------------------------------ helpers
    def _flat_due_mask(self, index: pd.DatetimeIndex) -> np.ndarray:
        """True on bars where an open position must be flattened at the close:
        the last bar that opens before force_flat_at on each trading day, and any
        bar opening between force_flat_at and the 18:00 New York session start."""
        h, m = (int(x) for x in self.cfg.force_flat_at.split(":"))
        cutoff = h * 60 + m
        ny = sessions.to_ny(index)
        mins = np.asarray(ny.hour * 60 + ny.minute)
        day = np.asarray(sessions.trading_day(index))
        before = (mins < cutoff) | (mins >= 18 * 60) if cutoff < 18 * 60 else mins < cutoff
        nxt_same_day = np.r_[day[1:] == day[:-1], False]
        nxt_before = np.r_[before[1:], False]
        return (before & ~(nxt_same_day & nxt_before)) | ~before

    def htf_view(self, tf: str) -> BarView:
        if tf not in self._htf:
            raise KeyError(f"timeframe {tf!r} not declared; add it to your strategy's `timeframes` list")
        view, counts = self._htf[tf]
        view._set(int(counts[self.i]))
        return view

    def _rt(self, p: Optional[float]) -> Optional[float]:
        return None if p is None else self.instrument.round_to_tick(p)

    @property
    def slip(self) -> float:
        return self.cfg.costs.slippage_ticks * self.instrument.tick_size

    # ------------------------------------------------------------------ orders
    def submit(self, side, qty, limit, stop, stop_loss, take_profit, tag, good_for_bars) -> Order:
        if limit is not None and stop is not None:
            raise ValueError("give either limit= or stop=, not both (stop-limit orders are not supported yet)")
        otype = LIMIT if limit is not None else STOP if stop is not None else MARKET
        price = limit if limit is not None else stop
        order = Order(
            id=self._next_id, side=side, qty=int(qty or self.cfg.default_qty), type=otype,
            price=self._rt(price), stop_loss=self._rt(stop_loss), take_profit=self._rt(take_profit),
            tag=tag, submitted_idx=self.i,
            expires_idx=None if good_for_bars is None else self.i + int(good_for_bars),
        )
        self._next_id += 1
        self.orders.append(order)
        return order

    def _open(self, order: Order, price: float, ts: pd.Timestamp, i: int) -> None:
        self.position = Position(
            side=order.side, qty=order.qty, entry_price=price, entry_time=ts, entry_idx=i,
            stop_loss=order.stop_loss, take_profit=order.take_profit, tag=order.tag,
            entry_type=order.type, initial_stop=order.stop_loss,
        )
        self._pos_ambiguous = False
        self._entry_this_segment = True
        # remaining entry orders stay pending; they can only fill once flat again

    def _close(self, price: float, ts: pd.Timestamp, i: int, reason: str) -> None:
        p = self.position
        pts = (price - p.entry_price) * p.side
        gross = pts * p.qty * self.instrument.point_value
        comm = 2 * self.cfg.costs.commission_per_side * p.qty
        risk = abs(p.entry_price - p.initial_stop) if p.initial_stop is not None else 0.0
        trade = Trade(
            side="long" if p.side == LONG else "short", qty=p.qty,
            entry_time=p.entry_time, entry_price=p.entry_price, exit_time=ts, exit_price=price,
            exit_reason=reason, pnl_points=pts, gross_pnl=gross, commission=comm, net_pnl=gross - comm,
            r_multiple=(pts / risk) if risk > 0 else None, initial_stop=p.initial_stop,
            take_profit=p.take_profit, mfe_points=p.max_favorable, mae_points=p.max_adverse,
            bars_held=i - p.entry_idx, tag=p.tag, entry_type=p.entry_type, ambiguous=self._pos_ambiguous,
        )
        self.trades.append(trade)
        self.realized += trade.net_pnl
        self.position = None
        self.exit_request = None
        self._exited_this_segment = True
        if self.on_trade_closed:
            self.on_trade_closed(trade)

    # ------------------------------------------------------------------ fills
    def _segment(self, o: float, h: float, l: float, c: float, ts: pd.Timestamp, i: int, first: bool) -> None:
        """Simulate one price segment (a whole bar, or one second of it)."""
        self._exited_this_segment = False
        self._entry_this_segment = False
        slip = self.slip

        if first:
            # market exit requested at the previous close
            if self.exit_request and self.position is not None:
                p = self.position
                self._close(o - p.side * slip, ts, i, self.exit_request)
                self._exited_this_segment = False  # a market exit at the open still lets entries work this bar
            # market entries
            if self.position is None:
                mkts = [od for od in self.orders if od.type == MARKET and od.submitted_idx < i]
                if mkts:
                    od = mkts[0]
                    self.orders = [x for x in self.orders if x.type != MARKET]
                    self._open(od, o + od.side * slip, ts, i)
                    self._entry_this_segment = False  # filled at the open: rest of the bar happens after
            else:
                # market orders are "fill at the next open or cancel": never left lingering
                self.orders = [x for x in self.orders if x.type != MARKET]

        # protective orders of a position that was open at the start of this segment
        p = self.position
        if p is not None and not self._entry_this_segment:
            self._check_exits(p, o, h, l, ts, i, at_open_checked=False)

        # resting limit / stop entries (only when flat, never right after an exit in the same segment)
        if self.position is None and not self._exited_this_segment:
            for od in list(self.orders):
                if od.type == MARKET or od.submitted_idx >= i:
                    continue
                px = self._entry_fill(od, o, h, l)
                if px is None:
                    continue
                self.orders.remove(od)
                self._open(od, px, ts, i)
                self._same_segment_after_entry(self.position, h, l, ts, i)
                break

        p = self.position
        if p is not None:
            fav = (h - p.entry_price) if p.side == LONG else (p.entry_price - l)
            adv = (p.entry_price - l) if p.side == LONG else (h - p.entry_price)
            p.max_favorable = max(p.max_favorable, fav)
            p.max_adverse = max(p.max_adverse, adv)

    def _through(self, side_beyond: bool, equal: bool) -> bool:
        return side_beyond or (equal and self.cfg.limit_fill == "touch")

    def _entry_fill(self, od: Order, o: float, h: float, l: float) -> Optional[float]:
        slip = self.slip
        if od.type == LIMIT:
            if od.side == LONG:
                if o <= od.price:
                    return o if o < od.price or self.cfg.limit_fill == "touch" else (od.price if l < od.price else None)
                return od.price if self._through(l < od.price, l == od.price) else None
            if o >= od.price:
                return o if o > od.price or self.cfg.limit_fill == "touch" else (od.price if h > od.price else None)
            return od.price if self._through(h > od.price, h == od.price) else None
        # stop entry
        if od.side == LONG:
            if o >= od.price:
                return o + slip
            return od.price + slip if h >= od.price else None
        if o <= od.price:
            return o - slip
        return od.price - slip if l <= od.price else None

    def _check_exits(self, p: Position, o, h, l, ts, i, at_open_checked) -> None:
        slip = self.slip
        sl, tp = p.stop_loss, p.take_profit
        long = p.side == LONG
        # gap through a level at the open
        if sl is not None and ((long and o <= sl) or (not long and o >= sl)):
            self._close(o - p.side * slip, ts, i, "stop")
            return
        if tp is not None and ((long and o > tp) or (not long and o < tp) or
                               (o == tp and self.cfg.limit_fill == "touch")):
            self._close(o, ts, i, "target")
            return
        hit_sl = sl is not None and ((long and l <= sl) or (not long and h >= sl))
        hit_tp = tp is not None and (self._through(h > tp, h == tp) if long else self._through(l < tp, l == tp))
        if hit_sl and hit_tp:
            self.stats["ambiguous_stop_assumed"] += 1
            self._pos_ambiguous = True
            self._close(sl - p.side * slip, ts, i, "stop")
        elif hit_sl:
            self._close(sl - p.side * slip, ts, i, "stop")
        elif hit_tp:
            self._close(tp, ts, i, "target")

    def _same_segment_after_entry(self, p: Position, h, l, ts, i) -> None:
        """Entered mid-segment: we don't know what happened after the fill, so
        only the stop can trigger (pessimistic); the target is not credited."""
        sl, tp = p.stop_loss, p.take_profit
        long = p.side == LONG
        hit_sl = sl is not None and ((long and l <= sl) or (not long and h >= sl))
        if hit_sl:
            hit_tp = tp is not None and ((long and h > tp) or (not long and l < tp))
            if hit_tp:
                self.stats["ambiguous_stop_assumed"] += 1
                self._pos_ambiguous = True
            self._close(sl - p.side * self.slip, ts, i, "stop")

    def process_bar(self, i: int) -> None:
        ts = self.times[i]
        active = self.position is not None or bool(self.orders)
        lo = hi = 0
        if self.fine is not None and active:
            lo, hi = self.f_lo[i], self.f_hi[i]
        if hi > lo:
            self.stats["bars_replayed_with_fine_data"] += 1
            p = self.position
            if p is not None and p.stop_loss is not None and p.take_profit is not None:
                long = p.side == LONG
                both = ((self.l[i] <= p.stop_loss) if long else (self.h[i] >= p.stop_loss)) and \
                       ((self.h[i] > p.take_profit) if long else (self.l[i] < p.take_profit))
                if both:
                    self.stats["ambiguous_resolved_with_fine_data"] += 1
            for k in range(lo, hi):
                fts = pd.Timestamp(self.f_t[k], tz="UTC")
                self._segment(self.f_o[k], self.f_h[k], self.f_l[k], self.f_c[k], fts, i, first=(k == lo))
        else:
            self._segment(self.o[i], self.h[i], self.l[i], self.c[i], ts, i, first=True)

    def forced_exits(self, i: int) -> None:
        if self.position is not None and self.cfg.flatten_on_roll and self.roll_last[i]:
            self._close(self.c[i] - self.position.side * self.slip, self.times[i] + self.interval, i, "roll")
            self.stats["forced_roll_exits"] += 1
        if self.cfg.flatten_on_roll and self.roll_last[i]:
            self.orders = []
            self.exit_request = None
        if self.position is not None and self.flat_due[i]:
            self._close(self.c[i] - self.position.side * self.slip, self.times[i] + self.interval, i, "time")
            self.stats["forced_time_exits"] += 1

    def expire_orders(self, i: int) -> None:
        if self.orders:
            self.orders = [o for o in self.orders if o.expires_idx is None or o.expires_idx > i]

    def mark(self, i: int) -> float:
        eq = self.cfg.initial_capital + self.realized
        p = self.position
        if p is not None:
            eq += (self.c[i] - p.entry_price) * p.side * p.qty * self.instrument.point_value
        self.equity_now = eq
        return eq


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    equity: pd.Series
    stats: dict
    config: dict
    strategy: str
    params: dict

    def summary(self) -> str:
        from backtester.report import format_stats
        return format_stats(self.stats, title=f"{self.strategy} {self.params}")

    def save(self, out_dir) -> "Path":
        from backtester.report import save_result
        return save_result(self, out_dir)


class Backtest:
    """Run one strategy over one bar series.

    bars:       base bars (e.g. 15s), index = bar open time UTC.
    fine_bars:  optional finer bars (e.g. 1s) used to replay bars where orders
                are working, so stop-vs-target order is known instead of guessed.
    """

    def __init__(self, strategy: Strategy, bars: pd.DataFrame, config: Optional[BacktestConfig] = None,
                 fine_bars: Optional[pd.DataFrame] = None):
        self.strategy = strategy
        self.cfg = config or BacktestConfig()
        if not bars.index.is_monotonic_increasing:
            bars = bars.sort_index()
        self.bars = bars
        self.fine = fine_bars
        self.instrument = get_instrument(self.cfg.symbol)

    def run(self) -> BacktestResult:
        from backtester.stats import compute_stats
        b = _Broker(self.bars, self.cfg, self.instrument, self.fine, list(self.strategy.timeframes))
        ctx = Context(b, self.strategy.p)
        b.on_trade_closed = lambda t: self.strategy.on_trade_closed(ctx, t)
        equity = np.empty(b.n)
        self.strategy.on_start(ctx)
        for i in range(b.n):
            b.i = i
            b.process_bar(i)
            b.forced_exits(i)
            b.expire_orders(i)
            equity[i] = b.mark(i)
            b.view._set(i + 1)
            self.strategy.on_bar(ctx)
        # close anything still open at the very end, at the last close
        if b.position is not None and b.n:
            b._close(b.c[-1], b.index[-1] + b.interval, b.n - 1, "end_of_data")
            equity[-1] = b.mark(b.n - 1)
        self.strategy.on_end(ctx)

        trades = pd.DataFrame([t.to_dict() for t in b.trades])
        eq = pd.Series(equity, index=self.bars.index + b.interval, name="equity")
        stats = compute_stats(trades, eq, self.cfg.initial_capital)
        stats.update(b.stats)
        return BacktestResult(trades=trades, equity=eq, stats=stats, config=self.cfg.to_dict(),
                              strategy=getattr(self.strategy, "name", type(self.strategy).__name__),
                              params=vars(self.strategy.p).copy())
