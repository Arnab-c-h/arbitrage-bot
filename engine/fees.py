"""
Zerodha Fee Model — Precise cost calculation for Indian market segments.

Every charge is computed per SEBI / exchange circulars as of FY 2025-26.
The model is stateless: give it turnover values, get back a cost breakdown.

References:
- Zerodha charges page: https://zerodha.com/charges
- NSE circular on transaction charges
- SEBI (Securities Transaction Tax) rates
- Indian Stamp Act, 2019 (as amended for securities)

IMPORTANT: This model assumes NSE execution.  BSE transaction charges
differ slightly — extend if BSE arbitrage legs are needed.
"""

from __future__ import annotations

from dataclasses import dataclass

from engine.entities import Segment


@dataclass(slots=True, frozen=True)
class FeeBreakdown:
    """Immutable fee receipt for a single round-trip trade."""
    buy_turnover: float
    sell_turnover: float
    segment: Segment
    brokerage: float
    stt: float
    txn_charges: float
    gst: float
    sebi_charges: float
    stamp_duty: float

    @property
    def total(self) -> float:
        return (
            self.brokerage
            + self.stt
            + self.txn_charges
            + self.gst
            + self.sebi_charges
            + self.stamp_duty
        )

    def as_dict(self) -> dict:
        return {
            "buy_turnover": round(self.buy_turnover, 2),
            "sell_turnover": round(self.sell_turnover, 2),
            "segment": self.segment.name,
            "brokerage": round(self.brokerage, 2),
            "stt": round(self.stt, 2),
            "txn_charges": round(self.txn_charges, 2),
            "gst": round(self.gst, 2),
            "sebi_charges": round(self.sebi_charges, 2),
            "stamp_duty": round(self.stamp_duty, 2),
            "total": round(self.total, 2),
        }


class ZerodhaFeeModel:
    """Calculates regulatory + brokerage costs for Zerodha on NSE.

    Usage:
        model = ZerodhaFeeModel()
        fees = model.calculate(
            buy_price=1500.0,
            sell_price=1505.0,
            quantity=100,
            segment=Segment.EQUITY_INTRADAY,
        )
        print(fees.total)  # total cost in INR

    All rates are instance attributes so they can be overridden for
    sensitivity analysis or if Zerodha / SEBI changes rates.
    """

    def __init__(self) -> None:
        # -----------------------------------------------------------------
        # Brokerage (common to both segments)
        # -----------------------------------------------------------------
        self.brokerage_pct = 0.0003       # 0.03% per executed order
        self.brokerage_cap = 20.0         # max ₹20 per order

        # -----------------------------------------------------------------
        # Equity Intraday (MIS) rates
        # -----------------------------------------------------------------
        self.eq_stt_pct = 0.00025         # 0.025% on SELL side only
        self.eq_txn_pct = 0.0000322       # NSE: 0.00322% on total turnover
        self.eq_stamp_pct = 0.00003       # 0.003% on BUY side only

        # -----------------------------------------------------------------
        # Futures rates
        # -----------------------------------------------------------------
        self.fut_stt_pct = 0.000125       # 0.0125% on SELL side only
        self.fut_txn_pct = 0.0000188      # 0.00188% on total turnover
        self.fut_stamp_pct = 0.000002     # 0.0002% on BUY side only

        # -----------------------------------------------------------------
        # Common statutory charges
        # -----------------------------------------------------------------
        self.gst_pct = 0.18               # 18% on (brokerage + txn charges)
        self.sebi_per_crore = 10.0        # ₹10 per crore of turnover
        self.crore = 1_00_00_000.0        # 1 crore in INR

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def calculate(
        self,
        buy_price: float,
        sell_price: float,
        quantity: int,
        segment: Segment,
    ) -> FeeBreakdown:
        """Compute full fee breakdown for a completed round-trip trade.

        Args:
            buy_price: Actual fill price on the buy leg.
            sell_price: Actual fill price on the sell leg.
            quantity: Number of shares / lots traded.
            segment: EQUITY_INTRADAY or FUTURES.

        Returns:
            FeeBreakdown with every component and the total.
        """
        buy_turnover = buy_price * quantity
        sell_turnover = sell_price * quantity
        total_turnover = buy_turnover + sell_turnover

        # --- Brokerage: min(0.03% of leg turnover, ₹20) per leg ---
        brokerage_buy = min(buy_turnover * self.brokerage_pct, self.brokerage_cap)
        brokerage_sell = min(sell_turnover * self.brokerage_pct, self.brokerage_cap)
        brokerage = brokerage_buy + brokerage_sell

        if segment == Segment.EQUITY_INTRADAY:
            stt = sell_turnover * self.eq_stt_pct
            txn_charges = total_turnover * self.eq_txn_pct
            stamp_duty = buy_turnover * self.eq_stamp_pct
        elif segment == Segment.FUTURES:
            stt = sell_turnover * self.fut_stt_pct
            txn_charges = total_turnover * self.fut_txn_pct
            stamp_duty = buy_turnover * self.fut_stamp_pct
        else:
            raise ValueError(f"Unsupported segment: {segment}")

        # --- GST: 18% on (brokerage + transaction charges) ---
        gst = (brokerage + txn_charges) * self.gst_pct

        # --- SEBI turnover fee: ₹10 per crore on total turnover ---
        sebi_charges = (total_turnover / self.crore) * self.sebi_per_crore

        return FeeBreakdown(
            buy_turnover=buy_turnover,
            sell_turnover=sell_turnover,
            segment=segment,
            brokerage=round(brokerage, 2),
            stt=round(stt, 2),
            txn_charges=round(txn_charges, 2),
            gst=round(gst, 2),
            sebi_charges=round(sebi_charges, 2),
            stamp_duty=round(stamp_duty, 2),
        )

    def equity_intraday(
        self, buy_price: float, sell_price: float, quantity: int
    ) -> FeeBreakdown:
        """Shorthand for equity intraday segment."""
        return self.calculate(buy_price, sell_price, quantity, Segment.EQUITY_INTRADAY)

    def futures(
        self, buy_price: float, sell_price: float, quantity: int
    ) -> FeeBreakdown:
        """Shorthand for futures segment."""
        return self.calculate(buy_price, sell_price, quantity, Segment.FUTURES)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def breakeven_move_pct(
        self, price: float, quantity: int, segment: Segment
    ) -> float:
        """Minimum price move (%) needed to break even after all costs.

        Useful for strategy filtering — if expected edge < breakeven,
        don't bother trading.
        """
        # Simulate a round-trip at identical price
        fees = self.calculate(price, price, quantity, segment)
        turnover = price * quantity
        if turnover == 0:
            return float("inf")
        return (fees.total / turnover) * 100.0

    def cost_per_lot(
        self, price: float, lot_size: int, segment: Segment
    ) -> float:
        """Total round-trip cost for one lot at a given price.

        Handy for quick mental math: "How much does one NIFTY futures
        lot cost me in fees alone?"
        """
        fees = self.calculate(price, price, lot_size, segment)
        return fees.total
