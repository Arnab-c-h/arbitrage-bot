"""
Execution Engine — the core backtest simulator.

Responsibilities:
1. Iterate through historical data bar-by-bar.
2. Invoke strategy.on_data() at each bar to collect Order signals.
3. Fill orders with realistic execution modeling (spread + slippage).
4. Track open positions, capital, and a FIFO-matched trade ledger.
5. Stamp every closed trade with ZerodhaFeeModel costs immediately.
6. Force square-off MIS positions at 15:20 IST.
7. Reject orders outside market hours or with insufficient capital.

The engine does NOT know what strategy it's running — it only speaks
the Order/Trade protocol.  Strategies cannot reach into engine state.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, time as dtime
from typing import TYPE_CHECKING, Optional, Protocol

from engine.entities import (
    BacktestResult,
    Order,
    OrderStatus,
    OrderType,
    Segment,
    Side,
    TickData,
    Trade,
)
from engine.fees import ZerodhaFeeModel

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Strategy protocol — minimal interface the engine requires.
# Full ABC comes in Phase 3; this lets the engine compile standalone.
# ---------------------------------------------------------------------------

class StrategyProtocol(Protocol):
    """What the engine expects from any strategy."""

    name: str

    def on_data(self, data_slice: dict[str, TickData]) -> list[Order]:
        """Called each bar.  Returns zero or more orders."""
        ...

    def on_fill(self, order: Order) -> None:
        """Notified when one of its orders is filled."""
        ...


# ---------------------------------------------------------------------------
# Open position record (internal to engine)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class _OpenPosition:
    """A single directional entry that hasn't been closed yet."""
    symbol: str
    side: Side
    quantity: int
    entry_order: Order
    segment: Segment


# ---------------------------------------------------------------------------
# Engine configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EngineConfig:
    """Tunable knobs for the execution engine."""

    initial_capital: float = 10_00_000.0       # 10 lakh INR
    default_slippage_pct: float = 0.0005       # 0.05% when no spread data
    spread_fraction: float = 0.5               # cross half the spread
    market_open: dtime = dtime(9, 15)          # IST
    market_close: dtime = dtime(15, 30)        # IST
    mis_square_off: dtime = dtime(15, 20)      # Zerodha MIS cutoff
    futures_lot_size: int = 75                 # NIFTY lot; override per symbol
    margin_pct_equity: float = 1.0             # 100% for cash segment
    margin_pct_futures: float = 0.15           # ~15% SPAN margin for NIFTY futs
    max_position_pct: float = 0.25             # max 25% capital in one position
    reject_outside_hours: bool = True


# ---------------------------------------------------------------------------
# Execution Engine
# ---------------------------------------------------------------------------

class ExecutionEngine:
    """Bar-by-bar backtest engine with realistic execution."""

    def __init__(
        self,
        fee_model: Optional[ZerodhaFeeModel] = None,
        config: Optional[EngineConfig] = None,
    ) -> None:
        self.fee_model = fee_model or ZerodhaFeeModel()
        self.config = config or EngineConfig()

        # State
        self.capital: float = self.config.initial_capital
        self.initial_capital: float = self.config.initial_capital
        self.open_positions: list[_OpenPosition] = []
        self.closed_trades: list[Trade] = []
        self.order_log: list[Order] = []
        self.peak_capital_used: float = 0.0

        # Per-bar tracking
        self._current_bar: dict[str, TickData] = {}
        self._bar_index: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        data: list[dict[str, TickData]],
        strategy: StrategyProtocol,
    ) -> BacktestResult:
        """Run a full backtest.

        Args:
            data: Time-aligned slices — each element is
                  {symbol: TickData} for one timestamp.
            strategy: Any object satisfying StrategyProtocol.

        Returns:
            BacktestResult with all trades and computed metrics.
        """
        self._reset()

        for i, bar_slice in enumerate(data):
            self._bar_index = i
            self._current_bar = bar_slice

            # --- 1. Check MIS square-off deadline ---
            self._check_mis_square_off(bar_slice)

            # --- 2. Strategy generates orders ---
            orders = strategy.on_data(bar_slice)

            # --- 3. Process each order ---
            for order in orders:
                self._process_order(order, bar_slice, strategy)

        # --- Force-close any remaining positions at last bar ---
        self._force_close_all(data[-1] if data else {}, strategy)

        # --- Build result ---
        result = BacktestResult(
            strategy_name=strategy.name,
            trades=list(self.closed_trades),
            peak_capital_used=self.peak_capital_used,
        )
        result.compute()
        return result

    # ------------------------------------------------------------------
    # Order processing
    # ------------------------------------------------------------------

    def _process_order(
        self,
        order: Order,
        bar_slice: dict[str, TickData],
        strategy: StrategyProtocol,
    ) -> None:
        """Validate, fill, and book a single order."""
        bar = bar_slice.get(order.symbol)
        if bar is None:
            order.status = OrderStatus.REJECTED
            self.order_log.append(order)
            logger.debug("Rejected %s: no data for symbol %s", order.order_id, order.symbol)
            return

        # --- Market hours check ---
        if self.config.reject_outside_hours:
            bar_time = bar.timestamp.time()
            if bar_time < self.config.market_open or bar_time > self.config.market_close:
                order.status = OrderStatus.REJECTED
                self.order_log.append(order)
                return

        # --- Compute fill price ---
        fill_price = self._compute_fill_price(order, bar)
        if fill_price is None:
            order.status = OrderStatus.REJECTED
            self.order_log.append(order)
            return

        # --- Capital / margin check ---
        required_margin = self._margin_required(fill_price, order.quantity, order.segment)
        capital_in_use = self._capital_in_use()

        is_closing = self._is_closing_order(order)
        if not is_closing:
            if capital_in_use + required_margin > self.capital:
                order.status = OrderStatus.REJECTED
                self.order_log.append(order)
                logger.debug(
                    "Rejected %s: insufficient margin (need %.2f, available %.2f)",
                    order.order_id, required_margin, self.capital - capital_in_use,
                )
                return

            # Max position size check
            if required_margin > self.capital * self.config.max_position_pct:
                order.status = OrderStatus.REJECTED
                self.order_log.append(order)
                return

        # --- Fill the order ---
        order.fill_price = fill_price
        order.fill_timestamp = bar.timestamp
        order.status = OrderStatus.FILLED
        self.order_log.append(order)

        # Track peak capital usage
        new_usage = self._capital_in_use()
        if new_usage > self.peak_capital_used:
            self.peak_capital_used = new_usage

        # Notify strategy
        strategy.on_fill(order)

        # --- Position management ---
        self._update_positions(order)

    def _compute_fill_price(self, order: Order, bar: TickData) -> Optional[float]:
        """Determine realistic fill price with spread and slippage.

        Market Buy:  close + spread/2 + slippage,  clamped to bar high
        Market Sell: close - spread/2 - slippage,  clamped to bar low
        Limit Buy:   fills at limit if bar.low <= limit, else None
        Limit Sell:  fills at limit if bar.high >= limit, else None
        """
        spread = bar.spread_estimate
        slippage_abs = bar.close * self.config.default_slippage_pct

        if order.order_type == OrderType.MARKET:
            if order.side == Side.BUY:
                raw = bar.close + (spread * self.config.spread_fraction) + slippage_abs
                fill = min(raw, bar.high)  # can't fill above bar high
                order.slippage_applied = fill - bar.close
            else:
                raw = bar.close - (spread * self.config.spread_fraction) - slippage_abs
                fill = max(raw, bar.low)  # can't fill below bar low
                order.slippage_applied = bar.close - fill

            if fill <= 0:
                return None
            return round(fill, 2)

        elif order.order_type == OrderType.LIMIT:
            if order.limit_price is None:
                return None

            if order.side == Side.BUY:
                # Limit buy fills if price dips to limit level
                if bar.low <= order.limit_price:
                    # Apply minor slippage even on limits (conservative)
                    fill = order.limit_price + (slippage_abs * 0.25)
                    fill = min(fill, bar.high)
                    order.slippage_applied = fill - order.limit_price
                    return round(fill, 2)
                return None
            else:
                # Limit sell fills if price rises to limit level
                if bar.high >= order.limit_price:
                    fill = order.limit_price - (slippage_abs * 0.25)
                    fill = max(fill, bar.low)
                    order.slippage_applied = order.limit_price - fill
                    return round(fill, 2)
                return None

        return None

    # ------------------------------------------------------------------
    # Position tracking (FIFO matching)
    # ------------------------------------------------------------------

    def _is_closing_order(self, order: Order) -> bool:
        """Check if this order would close or reduce an existing position."""
        for pos in self.open_positions:
            if pos.symbol == order.symbol and pos.side != order.side:
                return True
        return False

    def _update_positions(self, order: Order) -> None:
        """FIFO match: close oldest opposing positions first, then open new."""
        remaining_qty = order.quantity

        # Close opposing positions
        to_remove = []
        for i, pos in enumerate(self.open_positions):
            if remaining_qty <= 0:
                break
            if pos.symbol != order.symbol or pos.side == order.side:
                continue

            # This position is opposing — close it
            close_qty = min(remaining_qty, pos.quantity)
            self._close_position(pos, order, close_qty)

            remaining_qty -= close_qty
            pos.quantity -= close_qty
            if pos.quantity <= 0:
                to_remove.append(i)

        # Remove fully closed positions (reverse order to preserve indices)
        for i in reversed(to_remove):
            self.open_positions.pop(i)

        # Open new position with leftover quantity
        if remaining_qty > 0:
            self.open_positions.append(
                _OpenPosition(
                    symbol=order.symbol,
                    side=order.side,
                    quantity=remaining_qty,
                    entry_order=order,
                    segment=order.segment,
                )
            )

    def _close_position(
        self, pos: _OpenPosition, exit_order: Order, quantity: int
    ) -> None:
        """Create a Trade, stamp fees, record it."""
        entry = pos.entry_order
        trade = Trade(
            symbol=pos.symbol,
            segment=pos.segment,
            entry_order=entry,
            exit_order=exit_order,
            quantity=quantity,
        )

        # Determine buy/sell prices for the fee model
        if entry.side == Side.BUY:
            buy_price = entry.fill_price
            sell_price = exit_order.fill_price
        else:
            buy_price = exit_order.fill_price
            sell_price = entry.fill_price

        # Stamp fees
        fees = self.fee_model.calculate(
            buy_price=buy_price,
            sell_price=sell_price,
            quantity=quantity,
            segment=pos.segment,
        )
        trade.brokerage = fees.brokerage
        trade.stt = fees.stt
        trade.txn_charges = fees.txn_charges
        trade.gst = fees.gst
        trade.sebi_charges = fees.sebi_charges
        trade.stamp_duty = fees.stamp_duty

        # Finalise PnL
        trade.finalise()

        # Update capital with net PnL
        self.capital += trade.net_pnl

        self.closed_trades.append(trade)

    # ------------------------------------------------------------------
    # MIS square-off
    # ------------------------------------------------------------------

    def _check_mis_square_off(
        self, bar_slice: dict[str, TickData]
    ) -> None:
        """Force-close MIS positions at 15:20 IST."""
        any_ts = next(iter(bar_slice.values()), None)
        if any_ts is None:
            return

        bar_time = any_ts.timestamp.time()
        if bar_time < self.config.mis_square_off:
            return

        mis_positions = [
            p for p in self.open_positions
            if p.segment == Segment.EQUITY_INTRADAY
        ]
        for pos in mis_positions:
            bar = bar_slice.get(pos.symbol)
            if bar is None:
                continue

            # Create a forced market order in the opposite direction
            close_side = Side.SELL if pos.side == Side.BUY else Side.BUY
            forced_order = Order(
                symbol=pos.symbol,
                side=close_side,
                order_type=OrderType.MARKET,
                quantity=pos.quantity,
                segment=pos.segment,
                timestamp=any_ts.timestamp,
                tag="MIS_SQUAREOFF",
            )

            fill_price = self._compute_fill_price(forced_order, bar)
            if fill_price is not None:
                forced_order.fill_price = fill_price
                forced_order.fill_timestamp = bar.timestamp
                forced_order.status = OrderStatus.FILLED
                self.order_log.append(forced_order)
                self._close_position(pos, forced_order, pos.quantity)

        # Remove all squared-off MIS positions
        self.open_positions = [
            p for p in self.open_positions
            if p.segment != Segment.EQUITY_INTRADAY
        ]

    def _force_close_all(
        self, last_bar: dict[str, TickData], strategy: StrategyProtocol
    ) -> None:
        """Close every remaining position at the end of the dataset.

        This prevents the backtest from inflating PnL with unrealised gains.
        """
        while self.open_positions:
            pos = self.open_positions[0]
            bar = last_bar.get(pos.symbol)
            if bar is None:
                self.open_positions.pop(0)
                continue

            close_side = Side.SELL if pos.side == Side.BUY else Side.BUY
            forced_order = Order(
                symbol=pos.symbol,
                side=close_side,
                order_type=OrderType.MARKET,
                quantity=pos.quantity,
                segment=pos.segment,
                timestamp=bar.timestamp,
                tag="BACKTEST_END_CLOSE",
            )

            fill_price = self._compute_fill_price(forced_order, bar)
            if fill_price is not None:
                forced_order.fill_price = fill_price
                forced_order.fill_timestamp = bar.timestamp
                forced_order.status = OrderStatus.FILLED
                self.order_log.append(forced_order)
                strategy.on_fill(forced_order)
                self._close_position(pos, forced_order, pos.quantity)

            self.open_positions.pop(0)

    # ------------------------------------------------------------------
    # Capital / margin helpers
    # ------------------------------------------------------------------

    def _margin_required(
        self, price: float, quantity: int, segment: Segment
    ) -> float:
        """Compute margin locked for a new position."""
        notional = price * quantity
        if segment == Segment.EQUITY_INTRADAY:
            return notional * self.config.margin_pct_equity
        elif segment == Segment.FUTURES:
            return notional * self.config.margin_pct_futures
        return notional

    def _capital_in_use(self) -> float:
        """Total margin locked in open positions."""
        total = 0.0
        for pos in self.open_positions:
            if pos.entry_order.fill_price is not None:
                notional = pos.entry_order.fill_price * pos.quantity
                if pos.segment == Segment.EQUITY_INTRADAY:
                    total += notional * self.config.margin_pct_equity
                elif pos.segment == Segment.FUTURES:
                    total += notional * self.config.margin_pct_futures
        return total

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def _reset(self) -> None:
        """Clear all state for a fresh run."""
        self.capital = self.initial_capital
        self.open_positions.clear()
        self.closed_trades.clear()
        self.order_log.clear()
        self.peak_capital_used = 0.0
        self._current_bar = {}
        self._bar_index = 0
