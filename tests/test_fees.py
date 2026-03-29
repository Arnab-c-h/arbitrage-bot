"""
Validation tests for ZerodhaFeeModel.

Cross-checks against Zerodha's brokerage calculator for known trades.
"""

import sys
import os

# Handle Windows console encoding for INR symbol
if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from engine.fees import ZerodhaFeeModel, Segment


def test_equity_intraday_basic():
    """Equity intraday: Buy 100 shares at ₹1500, sell at ₹1505."""
    model = ZerodhaFeeModel()
    fees = model.equity_intraday(
        buy_price=1500.0, sell_price=1505.0, quantity=100
    )

    # Manual calculation:
    buy_turnover = 1500 * 100   # 150000
    sell_turnover = 1505 * 100  # 150500
    total_turnover = 300500

    # Brokerage: min(150000*0.0003, 20) + min(150500*0.0003, 20)
    #          = min(45.0, 20) + min(45.15, 20) = 20 + 20 = 40
    assert fees.brokerage == 40.0, f"Brokerage: {fees.brokerage}"

    # STT: 0.025% of sell side = 150500 * 0.00025 = 37.625 -> 37.62 (banker's rounding)
    assert fees.stt == 37.62, f"STT: {fees.stt}"

    # Txn: 0.00322% of total = 300500 * 0.0000322 = 9.6761 -> 9.68
    assert fees.txn_charges == 9.68, f"Txn: {fees.txn_charges}"

    # GST: 18% of (40 + 9.68) = 18% of 49.68 = 8.9424 -> 8.94
    assert fees.gst == 8.94, f"GST: {fees.gst}"

    # SEBI: 10 per crore of 300500 = 300500/10000000 * 10 = 0.3005 -> 0.30
    assert fees.sebi_charges == 0.30, f"SEBI: {fees.sebi_charges}"

    # Stamp: 0.003% of buy side = 150000 * 0.00003 = 4.50
    assert fees.stamp_duty == 4.50, f"Stamp: {fees.stamp_duty}"

    # Verify total is sum of components
    expected_total = fees.brokerage + fees.stt + fees.txn_charges + fees.gst + fees.sebi_charges + fees.stamp_duty
    assert abs(fees.total - expected_total) < 0.02, f"Total: {fees.total} vs {expected_total}"

    print(f"[PASS] Equity Intraday — Total fees: ₹{fees.total:.2f}")
    print(f"       On gross PnL of ₹{(1505-1500)*100:.2f}, net = ₹{(1505-1500)*100 - fees.total:.2f}")
    print(f"       Fee breakdown: {fees.as_dict()}")


def test_futures_basic():
    """Futures: Buy 1 NIFTY lot (75 qty) at ₹22000, sell at ₹22050."""
    model = ZerodhaFeeModel()
    fees = model.futures(
        buy_price=22000.0, sell_price=22050.0, quantity=75
    )

    buy_turnover = 22000 * 75     # 1650000
    sell_turnover = 22050 * 75    # 1653750
    total_turnover = 3303750

    # Brokerage: min(1650000*0.0003, 20) + min(1653750*0.0003, 20)
    #          = min(495, 20) + min(496.125, 20) = 20 + 20 = 40
    assert fees.brokerage == 40.0, f"Brokerage: {fees.brokerage}"

    # STT: 0.0125% of sell = 1653750 * 0.000125 = 206.71875 -> 206.72
    assert fees.stt == 206.72, f"STT: {fees.stt}"

    # Txn: 0.00188% of total = 3303750 * 0.0000188 = 62.1105 -> 62.11
    assert fees.txn_charges == 62.11, f"Txn: {fees.txn_charges}"

    # GST: 18% of (40 + 62.11) = 18% of 102.11 = 18.3798 -> 18.38
    assert fees.gst == 18.38, f"GST: {fees.gst}"

    # SEBI: 10 per crore of 3303750 = 3303750/10000000 * 10 = 3.30375 -> 3.30
    assert fees.sebi_charges == 3.30, f"SEBI: {fees.sebi_charges}"

    # Stamp: 0.0002% of buy = 1650000 * 0.000002 = 3.30
    assert fees.stamp_duty == 3.30, f"Stamp: {fees.stamp_duty}"

    print(f"[PASS] Futures — Total fees: ₹{fees.total:.2f}")
    gross = (22050 - 22000) * 75
    print(f"       On gross PnL of ₹{gross:.2f}, net = ₹{gross - fees.total:.2f}")
    print(f"       Fee breakdown: {fees.as_dict()}")


def test_breakeven():
    """Check breakeven move is sane."""
    model = ZerodhaFeeModel()

    eq_be = model.breakeven_move_pct(1500.0, 100, Segment.EQUITY_INTRADAY)
    fut_be = model.breakeven_move_pct(22000.0, 75, Segment.FUTURES)

    print(f"[PASS] Breakeven — Equity intraday: {eq_be:.4f}%, Futures: {fut_be:.4f}%")
    # Equity intraday breakeven should be ~0.06-0.08%
    assert 0.03 < eq_be < 0.15, f"Equity breakeven out of range: {eq_be}"
    # Futures breakeven should be ~0.02-0.04% (lower txn costs)
    assert 0.01 < fut_be < 0.10, f"Futures breakeven out of range: {fut_be}"


def test_brokerage_cap():
    """Verify brokerage is capped at ₹20 per order for large trades."""
    model = ZerodhaFeeModel()
    # Trade where 0.03% > ₹20
    fees = model.equity_intraday(buy_price=100000, sell_price=100000, quantity=10)
    # 0.03% of 1000000 = 300, should be capped at 20 per leg
    assert fees.brokerage == 40.0, f"Expected ₹40 cap, got ₹{fees.brokerage}"
    print(f"[PASS] Brokerage cap works — ₹{fees.brokerage} for ₹10L turnover per leg")


def test_small_trade_brokerage():
    """Verify brokerage is percentage-based for small trades."""
    model = ZerodhaFeeModel()
    # Trade where 0.03% < ₹20
    fees = model.equity_intraday(buy_price=100, sell_price=100, quantity=10)
    # 0.03% of 1000 = 0.30 per leg, total = 0.60
    assert fees.brokerage == 0.60, f"Expected ₹0.60, got ₹{fees.brokerage}"
    print(f"[PASS] Small trade brokerage — ₹{fees.brokerage} (pct-based, not capped)")


def test_cost_per_lot():
    """Quick utility check."""
    model = ZerodhaFeeModel()
    cost = model.cost_per_lot(22000.0, 75, Segment.FUTURES)
    print(f"[PASS] NIFTY futures round-trip cost at ₹22000: ₹{cost:.2f}")
    assert cost > 0


if __name__ == "__main__":
    test_equity_intraday_basic()
    test_futures_basic()
    test_breakeven()
    test_brokerage_cap()
    test_small_trade_brokerage()
    test_cost_per_lot()
    print("\n=== ALL FEE MODEL TESTS PASSED ===")
