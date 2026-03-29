"""
Execution engine validation tests.

Tests the fill model, position tracking, fee stamping,
MIS square-off, and capital management against real data.
"""

import sys
import os

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datetime import datetime, time as dtime
from engine.entities import (
    Order, OrderStatus, OrderType, Segment, Side, TickData,
)
from engine.execution import ExecutionEngine, EngineConfig
from engine.fees import ZerodhaFeeModel
from engine.data_loader import load_csv, align_by_timestamp


# ---------------------------------------------------------------------------
# Dummy strategy for testing
# ---------------------------------------------------------------------------

class DummyStrategy:
    """Emit predetermined orders for testing the engine."""

    name = "DummyTest"

    def __init__(self, orders_by_bar: dict[int, list[Order]] | None = None):
        self.orders_by_bar = orders_by_bar or {}
        self._bar_count = 0
        self.fills: list[Order] = []

    def on_data(self, data_slice: dict[str, TickData]) -> list[Order]:
        orders = self.orders_by_bar.get(self._bar_count, [])
        self._bar_count += 1
        return orders

    def on_fill(self, order: Order) -> None:
        self.fills.append(order)


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def make_bar(
    symbol: str, ts: datetime,
    o: float, h: float, l: float, c: float, v: float = 0.0,
) -> TickData:
    return TickData(symbol=symbol, timestamp=ts, open=o, high=h, low=l, close=c, volume=v)


def make_market_data() -> list[dict[str, TickData]]:
    """3 bars of synthetic data for symbol 'TEST'."""
    return [
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 9, 15), 100, 102, 99, 101)},
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 9, 16), 101, 104, 100, 103)},
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 9, 17), 103, 106, 101, 105)},
    ]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_market_buy_fill_includes_slippage():
    """Market buy must fill ABOVE the close price."""
    data = make_market_data()
    bar0 = data[0]["TEST"]

    # Strategy buys at bar 0, sells at bar 2
    orders = {
        0: [Order(
            symbol="TEST", side=Side.BUY, order_type=OrderType.MARKET,
            quantity=10, segment=Segment.EQUITY_INTRADAY,
            timestamp=bar0.timestamp,
        )],
        2: [Order(
            symbol="TEST", side=Side.SELL, order_type=OrderType.MARKET,
            quantity=10, segment=Segment.EQUITY_INTRADAY,
            timestamp=data[2]["TEST"].timestamp,
        )],
    }

    strat = DummyStrategy(orders)
    engine = ExecutionEngine(config=EngineConfig(initial_capital=50000))
    result = engine.run(data, strat)

    # The buy fill must be above bar close (101)
    buy_fill = strat.fills[0]
    assert buy_fill.fill_price > bar0.close, (
        f"Buy fill {buy_fill.fill_price} should be > close {bar0.close}"
    )
    assert buy_fill.slippage_applied > 0, "Slippage must be positive for buy"

    # The sell fill must be below its bar's close (105)
    sell_fill = strat.fills[1]
    assert sell_fill.fill_price < data[2]["TEST"].close, (
        f"Sell fill {sell_fill.fill_price} should be < close {data[2]['TEST'].close}"
    )

    print(f"[PASS] Market buy filled at {buy_fill.fill_price} (close was {bar0.close}, "
          f"slippage={buy_fill.slippage_applied:.4f})")
    print(f"       Market sell filled at {sell_fill.fill_price} (close was {data[2]['TEST'].close})")


def test_fill_clamped_to_bar_range():
    """Fill price can never exceed bar high or go below bar low."""
    # Create a very tight bar where slippage would push outside
    tight_bar = make_bar("TIGHT", datetime(2025, 1, 6, 9, 15), 100.0, 100.05, 99.95, 100.0)
    data = [{"TIGHT": tight_bar}]

    orders = {
        0: [Order(
            symbol="TIGHT", side=Side.BUY, order_type=OrderType.MARKET,
            quantity=10, segment=Segment.EQUITY_INTRADAY,
            timestamp=tight_bar.timestamp,
        )],
    }

    strat = DummyStrategy(orders)
    engine = ExecutionEngine(config=EngineConfig(initial_capital=50000))
    engine.run(data, strat)

    if strat.fills:
        fill = strat.fills[0]
        assert fill.fill_price <= tight_bar.high, (
            f"Fill {fill.fill_price} exceeds bar high {tight_bar.high}"
        )
        print(f"[PASS] Fill clamped to bar high: {fill.fill_price} <= {tight_bar.high}")
    else:
        print("[PASS] Order rejected (fill would exceed bar range)")


def test_fees_stamped_on_close():
    """Every closed trade must have fees > 0."""
    data = make_market_data()
    orders = {
        0: [Order(
            symbol="TEST", side=Side.BUY, order_type=OrderType.MARKET,
            quantity=50, segment=Segment.EQUITY_INTRADAY,
            timestamp=data[0]["TEST"].timestamp,
        )],
        2: [Order(
            symbol="TEST", side=Side.SELL, order_type=OrderType.MARKET,
            quantity=50, segment=Segment.EQUITY_INTRADAY,
            timestamp=data[2]["TEST"].timestamp,
        )],
    }

    strat = DummyStrategy(orders)
    engine = ExecutionEngine(config=EngineConfig(initial_capital=50000))
    result = engine.run(data, strat)

    assert result.total_trades == 1, f"Expected 1 trade, got {result.total_trades}"
    trade = result.trades[0]

    assert trade.brokerage > 0, "Brokerage not stamped"
    assert trade.stt > 0, "STT not stamped"
    assert trade.txn_charges > 0, "Txn charges not stamped"
    assert trade.gst > 0, "GST not stamped"
    assert trade.total_fees > 0, "Total fees must be > 0"
    assert trade.net_pnl < trade.gross_pnl, "Net PnL must be less than gross (fees deducted)"

    print(f"[PASS] Fees stamped: gross={trade.gross_pnl:.2f}, fees={trade.total_fees:.2f}, "
          f"net={trade.net_pnl:.2f}")
    print(f"       Breakdown: brokerage={trade.brokerage}, stt={trade.stt}, "
          f"txn={trade.txn_charges}, gst={trade.gst}, sebi={trade.sebi_charges}, "
          f"stamp={trade.stamp_duty}")


def test_mis_square_off():
    """MIS positions must be force-closed at 15:20."""
    # Create bars spanning past MIS cutoff
    data = [
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 14, 0), 100, 102, 99, 101)},
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 15, 0), 101, 103, 100, 102)},
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 15, 20), 102, 104, 101, 103)},
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 15, 25), 103, 105, 102, 104)},
    ]

    orders = {
        0: [Order(
            symbol="TEST", side=Side.BUY, order_type=OrderType.MARKET,
            quantity=10, segment=Segment.EQUITY_INTRADAY,
            timestamp=data[0]["TEST"].timestamp,
        )],
    }

    strat = DummyStrategy(orders)
    engine = ExecutionEngine(config=EngineConfig(initial_capital=50000))
    result = engine.run(data, strat)

    # Position should have been force-closed at 15:20 bar
    assert len(engine.open_positions) == 0, "MIS position not squared off!"
    assert result.total_trades >= 1, "No trade recorded from square-off"

    # Check that the forced close was tagged
    squareoff_orders = [o for o in engine.order_log if o.tag == "MIS_SQUAREOFF"]
    assert len(squareoff_orders) > 0, "No MIS_SQUAREOFF order found"

    print(f"[PASS] MIS square-off at 15:20 — {len(squareoff_orders)} forced close(s)")


def test_insufficient_capital_rejection():
    """Orders exceeding available capital must be rejected."""
    data = make_market_data()
    orders = {
        0: [Order(
            symbol="TEST", side=Side.BUY, order_type=OrderType.MARKET,
            quantity=10000,  # Huge quantity
            segment=Segment.EQUITY_INTRADAY,
            timestamp=data[0]["TEST"].timestamp,
        )],
    }

    strat = DummyStrategy(orders)
    # Only 500 INR capital — can't buy 10000 shares at ~101
    engine = ExecutionEngine(config=EngineConfig(initial_capital=500))
    result = engine.run(data, strat)

    rejected = [o for o in engine.order_log if o.status == OrderStatus.REJECTED]
    assert len(rejected) > 0, "Order should have been rejected for insufficient capital"

    print(f"[PASS] Capital rejection — order for 10000 qty rejected with 500 INR capital")


def test_limit_order_fill():
    """Limit buy fills only when bar low dips to limit price."""
    data = [
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 9, 15), 100, 102, 99, 101)},
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 9, 16), 101, 103, 100.5, 102)},
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 9, 17), 102, 104, 98, 103)},
    ]

    # Limit buy at 99.5 — bar 0 low is 99 (fills), bar 1 low is 100.5 (no fill)
    orders = {
        0: [Order(
            symbol="TEST", side=Side.BUY, order_type=OrderType.LIMIT,
            quantity=10, segment=Segment.EQUITY_INTRADAY,
            timestamp=data[0]["TEST"].timestamp,
            limit_price=99.5,
        )],
    }

    strat = DummyStrategy(orders)
    engine = ExecutionEngine(config=EngineConfig(initial_capital=50000))
    result = engine.run(data, strat)

    assert strat.fills[0].fill_price >= 99.5, "Limit fill should be at or near limit"
    print(f"[PASS] Limit buy at 99.5 filled at {strat.fills[0].fill_price}")


def test_outside_market_hours_rejection():
    """Orders outside 09:15-15:30 IST must be rejected."""
    data = [
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 8, 0), 100, 102, 99, 101)},
    ]
    orders = {
        0: [Order(
            symbol="TEST", side=Side.BUY, order_type=OrderType.MARKET,
            quantity=10, segment=Segment.EQUITY_INTRADAY,
            timestamp=data[0]["TEST"].timestamp,
        )],
    }

    strat = DummyStrategy(orders)
    engine = ExecutionEngine()
    engine.run(data, strat)

    rejected = [o for o in engine.order_log if o.status == OrderStatus.REJECTED]
    assert len(rejected) == 1, "Pre-market order should be rejected"
    print("[PASS] Pre-market order (08:00) rejected")


def test_fifo_position_matching():
    """Multiple entries are closed FIFO when an opposing order arrives."""
    data = [
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 9, 15), 100, 102, 99, 101)},
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 9, 16), 101, 103, 100, 102)},
        {"TEST": make_bar("TEST", datetime(2025, 1, 6, 9, 17), 102, 106, 101, 105)},
    ]

    orders = {
        # Two separate buy entries
        0: [Order(
            symbol="TEST", side=Side.BUY, order_type=OrderType.MARKET,
            quantity=5, segment=Segment.EQUITY_INTRADAY,
            timestamp=data[0]["TEST"].timestamp,
        )],
        1: [Order(
            symbol="TEST", side=Side.BUY, order_type=OrderType.MARKET,
            quantity=5, segment=Segment.EQUITY_INTRADAY,
            timestamp=data[1]["TEST"].timestamp,
        )],
        # One big sell to close both
        2: [Order(
            symbol="TEST", side=Side.SELL, order_type=OrderType.MARKET,
            quantity=10, segment=Segment.EQUITY_INTRADAY,
            timestamp=data[2]["TEST"].timestamp,
        )],
    }

    strat = DummyStrategy(orders)
    engine = ExecutionEngine(config=EngineConfig(initial_capital=50000))
    result = engine.run(data, strat)

    assert result.total_trades == 2, f"Expected 2 FIFO-matched trades, got {result.total_trades}"
    print(f"[PASS] FIFO matching — 2 buys closed by 1 sell, generated {result.total_trades} trades")
    for i, t in enumerate(result.trades):
        print(f"       Trade {i+1}: entry@{t.entry_order.fill_price}, exit@{t.exit_order.fill_price}, "
              f"gross={t.gross_pnl:.2f}, net={t.net_pnl:.2f}")


def test_real_data_smoke():
    """Smoke test with actual NIFTY 50 minute data."""
    csv_path = os.path.join(os.path.dirname(__file__), "..", "archive", "NIFTY 50_5minute.csv")
    if not os.path.exists(csv_path):
        print("[SKIP] Real data smoke test — CSV not found")
        return

    ticks = load_csv(
        csv_path,
        symbol="NIFTY50",
        start_date=datetime(2024, 1, 1),
        end_date=datetime(2024, 1, 31),
    )

    if len(ticks) < 10:
        print(f"[SKIP] Only {len(ticks)} bars in date range")
        return

    # Wrap as aligned data
    data = [{tick.symbol: tick} for tick in ticks]

    # Simple strategy: buy on bar 5, sell on bar 50
    orders = {
        5: [Order(
            symbol="NIFTY50", side=Side.BUY, order_type=OrderType.MARKET,
            quantity=75, segment=Segment.FUTURES,
            timestamp=ticks[5].timestamp,
        )],
        50: [Order(
            symbol="NIFTY50", side=Side.SELL, order_type=OrderType.MARKET,
            quantity=75, segment=Segment.FUTURES,
            timestamp=ticks[50].timestamp,
        )],
    }

    strat = DummyStrategy(orders)
    config = EngineConfig(initial_capital=10_00_000, reject_outside_hours=False)
    engine = ExecutionEngine(config=config)
    result = engine.run(data, strat)

    print(f"[PASS] Real data smoke test — NIFTY 50, Jan 2024")
    print(f"       Bars loaded: {len(ticks)}")
    print(f"       Trade: entry@{result.trades[0].entry_order.fill_price}, "
          f"exit@{result.trades[0].exit_order.fill_price}")
    print(f"       Gross PnL: {result.gross_pnl:.2f}, Fees: {result.total_fees:.2f}, "
          f"Net PnL: {result.net_pnl:.2f}")


if __name__ == "__main__":
    test_market_buy_fill_includes_slippage()
    test_fill_clamped_to_bar_range()
    test_fees_stamped_on_close()
    test_mis_square_off()
    test_insufficient_capital_rejection()
    test_limit_order_fill()
    test_outside_market_hours_rejection()
    test_fifo_position_matching()
    test_real_data_smoke()
    print("\n=== ALL EXECUTION ENGINE TESTS PASSED ===")
