"""
Domain entities for the arbitrage backtesting engine.

All data structures are pure — no business logic, no side effects.
They exist solely to carry typed data between modules.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Optional
from uuid import uuid4


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class Side(Enum):
    BUY = auto()
    SELL = auto()


class OrderType(Enum):
    MARKET = auto()
    LIMIT = auto()


class Segment(Enum):
    EQUITY_INTRADAY = auto()   # MIS — must square off by 15:20 IST
    FUTURES = auto()            # NRML or MIS on F&O segment


class OrderStatus(Enum):
    PENDING = auto()
    FILLED = auto()
    CANCELLED = auto()
    REJECTED = auto()


# ---------------------------------------------------------------------------
# Tick / Bar Data
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class TickData:
    """Single OHLCV bar — agnostic to timeframe."""
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0

    @property
    def mid(self) -> float:
        """Midpoint of high-low range — proxy for fair value."""
        return (self.high + self.low) / 2.0

    @property
    def spread_estimate(self) -> float:
        """Rough bid-ask spread estimate from bar range.

        For index data where true L2 book is unavailable, we use a fraction
        of the bar range.  Conservative: 20% of (high - low).
        Floor at 0.01 to avoid division-by-zero downstream.
        """
        return max((self.high - self.low) * 0.20, 0.01)


# ---------------------------------------------------------------------------
# Orders
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Order:
    """Immutable intent to trade.  Strategies emit these; only the
    ExecutionEngine may transition them to FILLED."""

    symbol: str
    side: Side
    order_type: OrderType
    quantity: int
    segment: Segment
    timestamp: datetime                     # when the strategy submitted it
    limit_price: Optional[float] = None     # required if LIMIT
    tag: str = ""                           # strategy can label orders
    order_id: str = field(default_factory=lambda: uuid4().hex[:12])
    status: OrderStatus = OrderStatus.PENDING
    fill_price: Optional[float] = None
    fill_timestamp: Optional[datetime] = None
    slippage_applied: float = 0.0           # recorded by engine

    @property
    def turnover(self) -> float:
        """Fill price * quantity.  Zero if not yet filled."""
        if self.fill_price is None:
            return 0.0
        return self.fill_price * self.quantity


# ---------------------------------------------------------------------------
# Trades (closed round-trips)
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class Trade:
    """A completed round-trip: entry + exit.

    Created by the ExecutionEngine when a position is fully closed.
    Fee breakdown is attached immediately on creation.
    """

    trade_id: str = field(default_factory=lambda: uuid4().hex[:12])
    symbol: str = ""
    segment: Segment = Segment.EQUITY_INTRADAY
    entry_order: Optional[Order] = None
    exit_order: Optional[Order] = None
    quantity: int = 0

    # PnL
    gross_pnl: float = 0.0
    total_fees: float = 0.0
    net_pnl: float = 0.0

    # Fee breakdown (filled by ZerodhaFeeModel)
    brokerage: float = 0.0
    stt: float = 0.0
    txn_charges: float = 0.0
    gst: float = 0.0
    sebi_charges: float = 0.0
    stamp_duty: float = 0.0

    # Timing
    entry_time: Optional[datetime] = None
    exit_time: Optional[datetime] = None
    holding_seconds: float = 0.0

    def finalise(self) -> None:
        """Compute derived fields after fees are stamped."""
        if self.entry_order and self.exit_order:
            if self.entry_order.side == Side.BUY:
                self.gross_pnl = (
                    (self.exit_order.fill_price - self.entry_order.fill_price)
                    * self.quantity
                )
            else:
                # Short first, buy to cover
                self.gross_pnl = (
                    (self.entry_order.fill_price - self.exit_order.fill_price)
                    * self.quantity
                )
            self.entry_time = self.entry_order.fill_timestamp
            self.exit_time = self.exit_order.fill_timestamp
            if self.entry_time and self.exit_time:
                self.holding_seconds = (
                    self.exit_time - self.entry_time
                ).total_seconds()

        self.total_fees = (
            self.brokerage
            + self.stt
            + self.txn_charges
            + self.gst
            + self.sebi_charges
            + self.stamp_duty
        )
        self.net_pnl = self.gross_pnl - self.total_fees


# ---------------------------------------------------------------------------
# Backtest Result (aggregate)
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    """Aggregate stats from a single strategy run."""

    strategy_name: str = ""
    trades: list[Trade] = field(default_factory=list)

    # Aggregate metrics — computed by calling compute()
    total_trades: int = 0
    winners: int = 0
    losers: int = 0
    win_rate: float = 0.0
    gross_pnl: float = 0.0
    total_fees: float = 0.0
    net_pnl: float = 0.0
    max_drawdown: float = 0.0
    sharpe_ratio: float = 0.0
    profit_factor: float = 0.0
    avg_holding_seconds: float = 0.0
    peak_capital_used: float = 0.0

    def compute(self, risk_free_rate_annual: float = 0.065) -> None:
        """Derive all aggregate metrics from the trade list.

        Args:
            risk_free_rate_annual: Indian 10Y govt bond yield (~6.5%).
                Used for Sharpe denominator.
        """
        import math

        if not self.trades:
            return

        self.total_trades = len(self.trades)
        self.winners = sum(1 for t in self.trades if t.net_pnl > 0)
        self.losers = sum(1 for t in self.trades if t.net_pnl <= 0)
        self.win_rate = self.winners / self.total_trades if self.total_trades else 0.0
        self.gross_pnl = sum(t.gross_pnl for t in self.trades)
        self.total_fees = sum(t.total_fees for t in self.trades)
        self.net_pnl = sum(t.net_pnl for t in self.trades)
        self.avg_holding_seconds = (
            sum(t.holding_seconds for t in self.trades) / self.total_trades
        )

        # Profit factor
        gross_wins = sum(t.net_pnl for t in self.trades if t.net_pnl > 0)
        gross_losses = abs(sum(t.net_pnl for t in self.trades if t.net_pnl <= 0))
        self.profit_factor = (
            gross_wins / gross_losses if gross_losses > 0 else float("inf")
        )

        # Max drawdown on cumulative net PnL curve
        cumulative = 0.0
        peak = 0.0
        max_dd = 0.0
        for t in self.trades:
            cumulative += t.net_pnl
            if cumulative > peak:
                peak = cumulative
            dd = peak - cumulative
            if dd > max_dd:
                max_dd = dd
        self.max_drawdown = max_dd

        # Sharpe ratio (annualised, assuming ~252 trading days)
        returns = [t.net_pnl for t in self.trades]
        mean_ret = sum(returns) / len(returns)
        variance = sum((r - mean_ret) ** 2 for r in returns) / len(returns)
        std_ret = math.sqrt(variance) if variance > 0 else 1e-9

        # Per-trade risk-free rate (rough: annual / estimated trades per year)
        # Conservative: assume 5 trades/day * 252 days = 1260 trades/year
        trades_per_year = max(self.total_trades, 1260)
        rf_per_trade = risk_free_rate_annual / trades_per_year

        self.sharpe_ratio = (
            (mean_ret - rf_per_trade) / std_ret * math.sqrt(trades_per_year)
        )

    def summary(self) -> dict:
        """Serialisable summary for logging / filtering."""
        return {
            "strategy": self.strategy_name,
            "total_trades": self.total_trades,
            "win_rate": round(self.win_rate, 4),
            "gross_pnl": round(self.gross_pnl, 2),
            "total_fees": round(self.total_fees, 2),
            "net_pnl": round(self.net_pnl, 2),
            "max_drawdown": round(self.max_drawdown, 2),
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "profit_factor": round(self.profit_factor, 4),
            "avg_holding_seconds": round(self.avg_holding_seconds, 1),
        }
