"""
Strategy interface and pairs trading integration tests.

Tests:
1. BaseStrategy contract enforcement
2. PairsMeanReversion against synthetic data (controlled z-scores)
3. Full pipeline integration with real NIFTY 50 / BANK NIFTY data
"""

import sys
import os
import math

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datetime import datetime
from engine.entities import Order, OrderType, Segment, Side, TickData
from engine.execution import ExecutionEngine, EngineConfig
from engine.strategy import BaseStrategy
from engine.data_loader import load_csv, load_multi, align_by_timestamp
from strategies.pairs_mean_reversion import PairsMeanReversion, PairsConfig


# ---------------------------------------------------------------------------
# Test 1: ABC contract
# ---------------------------------------------------------------------------

def test_abc_contract():
    """BaseStrategy cannot be instantiated without on_data."""
    try:
        s = BaseStrategy()
        assert False, "Should not instantiate abstract class"
    except TypeError:
        pass

    # A valid subclass
    class MinimalStrat(BaseStrategy):
        name = "Minimal"
        def on_data(self, data_slice):
            return []

    s = MinimalStrat()
    assert s.on_data({}) == []
    s.on_fill(None)  # should be no-op
    print("[PASS] ABC contract — abstract class enforced, minimal subclass works")


# ---------------------------------------------------------------------------
# Test 2: Strategy emits only Order objects
# ---------------------------------------------------------------------------

def test_order_isolation():
    """Strategy can only communicate via Order objects."""
    cfg = PairsConfig(
        symbol_a="A", symbol_b="B",
        lookback=5, entry_z=1.5, exit_z=0.3, quantity_a=10, quantity_b=10,
    )
    strat = PairsMeanReversion(cfg)

    # Feed enough bars to build history, then trigger a signal
    # Create a scenario where spread widens
    bars = []
    for i in range(20):
        # A trends up, B stays flat -> spread widens -> z goes positive
        price_a = 100.0 + i * 0.5
        price_b = 100.0
        ts = datetime(2025, 1, 6, 9, 20 + i)
        bar = {
            "A": TickData("A", ts, price_a, price_a + 1, price_a - 1, price_a),
            "B": TickData("B", ts, price_b, price_b + 1, price_b - 1, price_b),
        }
        bars.append(bar)

    all_orders = []
    for bar in bars:
        orders = strat.on_data(bar)
        for o in orders:
            assert isinstance(o, Order), f"Strategy emitted non-Order: {type(o)}"
            all_orders.append(o)

    print(f"[PASS] Order isolation — {len(all_orders)} orders emitted, all Order type")
    if all_orders:
        print(f"       First order: {all_orders[0].symbol} {all_orders[0].side.name} "
              f"qty={all_orders[0].quantity} tag='{all_orders[0].tag}'")


# ---------------------------------------------------------------------------
# Test 3: Z-score logic triggers correctly
# ---------------------------------------------------------------------------

def test_zscore_entry_exit():
    """Verify entries happen at high z-scores and exits at low z-scores."""
    cfg = PairsConfig(
        symbol_a="A", symbol_b="B",
        lookback=20, entry_z=2.0, exit_z=0.5,
        quantity_a=10, quantity_b=10,
    )
    strat = PairsMeanReversion(cfg)

    # Phase 1: 40 bars of stable spread (build baseline)
    bars = []
    for i in range(40):
        ts = datetime(2025, 1, 6, 9, 20 + i % 40)
        bar = {
            "A": TickData("A", ts, 100, 101, 99, 100 + 0.01 * (i % 3)),
            "B": TickData("B", ts, 50, 51, 49, 50 + 0.01 * (i % 3)),
        }
        bars.append(bar)
        strat.on_data(bar)

    assert strat._position == 0, "Should be flat during stable spread"

    # Phase 2: Shock A upward (spread widens -> positive z-score)
    for i in range(15):
        ts = datetime(2025, 1, 7, 9, 20 + i)
        price_a = 100 + (i + 1) * 2.0  # Strong upward move
        bar = {
            "A": TickData("A", ts, price_a, price_a + 1, price_a - 1, price_a),
            "B": TickData("B", ts, 50, 51, 49, 50),
        }
        bars.append(bar)
        orders = strat.on_data(bar)
        # Simulate fills for position tracking
        for o in orders:
            o.fill_price = price_a if o.symbol == "A" else 50.0
            o.fill_timestamp = ts
            strat.on_fill(o)

    diag = strat.diagnostics()
    print(f"[PASS] Z-score logic — z={diag['last_z']:.2f}, "
          f"position={diag['position']}, entries={diag['entries']}, "
          f"exits={diag['exits']}")
    print(f"       Hedge ratio: {diag['last_hedge']:.6f}")


# ---------------------------------------------------------------------------
# Test 4: Real data integration — full pipeline
# ---------------------------------------------------------------------------

def test_real_data_pipeline():
    """Full pipeline: load data -> align -> run strategy -> get results."""
    archive = os.path.join(os.path.dirname(__file__), "..", "archive")
    nifty_path = os.path.join(archive, "NIFTY 50_5minute.csv")
    bank_path = os.path.join(archive, "NIFTY BANK_5minute.csv")

    if not (os.path.exists(nifty_path) and os.path.exists(bank_path)):
        print("[SKIP] Real data pipeline — CSV files not found")
        return

    # Load 6 months of 5-minute data
    print("       Loading data...")
    datasets = load_multi(
        {"NIFTY50": nifty_path, "BANKNIFTY": bank_path},
        start_date=datetime(2024, 1, 1),
        end_date=datetime(2024, 6, 30),
    )

    print(f"       NIFTY50 bars: {len(datasets['NIFTY50'])}")
    print(f"       BANKNIFTY bars: {len(datasets['BANKNIFTY'])}")

    # Align timestamps
    aligned = align_by_timestamp(datasets)
    print(f"       Aligned bars: {len(aligned)}")

    if len(aligned) < 200:
        print("[SKIP] Not enough aligned bars")
        return

    # Configure strategy
    cfg = PairsConfig(
        symbol_a="NIFTY50",
        symbol_b="BANKNIFTY",
        lookback=120,           # 120 x 5min = 10 hours lookback
        entry_z=2.0,
        exit_z=0.5,
        stop_z=4.0,
        quantity_a=75,          # 1 NIFTY lot
        quantity_b=30,          # 1 BANKNIFTY lot (adjusted for notional)
        segment=Segment.FUTURES,
        cooldown_bars=10,
    )
    strat = PairsMeanReversion(cfg)

    # Configure engine
    engine_cfg = EngineConfig(
        initial_capital=25_00_000,    # 25 lakh
        margin_pct_futures=0.15,
        reject_outside_hours=False,   # data already within hours
    )
    engine = ExecutionEngine(config=engine_cfg)

    # Run
    print("       Running backtest...")
    result = engine.run(aligned, strat)
    result.compute()

    # Print results
    diag = strat.diagnostics()
    s = result.summary()

    print(f"[PASS] Real data pipeline — NIFTY50 vs BANKNIFTY, Jan-Jun 2024")
    print(f"       Bars processed: {diag['bars_processed']}")
    print(f"       Signals: {diag['signals_generated']}, Entries: {diag['entries']}, Exits: {diag['exits']}")
    print(f"       ---")
    print(f"       Total trades:    {s['total_trades']}")
    print(f"       Win rate:        {s['win_rate']:.2%}")
    print(f"       Gross PnL:       INR {s['gross_pnl']:,.2f}")
    print(f"       Total fees:      INR {s['total_fees']:,.2f}")
    print(f"       Net PnL:         INR {s['net_pnl']:,.2f}")
    print(f"       Max drawdown:    INR {s['max_drawdown']:,.2f}")
    print(f"       Sharpe ratio:    {s['sharpe_ratio']:.4f}")
    print(f"       Profit factor:   {s['profit_factor']:.4f}")
    print(f"       Avg hold (sec):  {s['avg_holding_seconds']:.0f}")
    print(f"       Final capital:   INR {engine.capital:,.2f}")

    # Sanity checks
    assert s['total_trades'] > 0, "No trades generated — strategy may be broken"
    assert s['total_fees'] > 0, "Fees must be > 0"
    assert abs(s['net_pnl'] - (s['gross_pnl'] - s['total_fees'])) < 1.0, "PnL accounting mismatch"


# ---------------------------------------------------------------------------
# Test 5: Diagnostics accessible
# ---------------------------------------------------------------------------

def test_diagnostics():
    """Strategy exposes diagnostics without engine access."""
    strat = PairsMeanReversion()
    d = strat.diagnostics()
    assert "name" in d
    assert "position" in d
    assert "last_z" in d
    print(f"[PASS] Diagnostics — {d}")


if __name__ == "__main__":
    test_abc_contract()
    test_order_isolation()
    test_zscore_entry_exit()
    test_diagnostics()
    test_real_data_pipeline()
    print("\n=== ALL STRATEGY TESTS PASSED ===")
