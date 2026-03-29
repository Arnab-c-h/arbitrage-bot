"""
Statistical Arbitrage: Pairs Mean Reversion

Trades the z-score of the spread between two correlated indices
(default: NIFTY 50 vs BANK NIFTY).

Logic:
    spread(t) = log(price_A) - hedge_ratio * log(price_B)
    z_score(t) = (spread(t) - rolling_mean(spread)) / rolling_std(spread)

    If z_score > +entry_z:  spread is too wide  -> short A, long B
    If z_score < -entry_z:  spread is too narrow -> long A, short B
    If |z_score| < exit_z:  spread reverted      -> close both legs

The hedge ratio is recalculated on a rolling basis using OLS regression
over the lookback window.  This adapts to regime changes rather than
assuming a static relationship.

Risk controls:
    - Max one active pair position at a time
    - No re-entry within cooldown_bars after a close
    - Intraday only — all positions closed before 15:15 IST
    - Orders only during market hours (09:20 to 15:15)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import time as dtime

from engine.entities import Order, OrderType, Segment, Side, TickData
from engine.strategy import BaseStrategy


@dataclass
class PairsConfig:
    """All tunable parameters for the pairs strategy."""
    symbol_a: str = "NIFTY50"
    symbol_b: str = "BANKNIFTY"
    lookback: int = 120                # bars for rolling mean/std/hedge
    entry_z: float = 2.0               # z-score to enter
    exit_z: float = 0.5                # z-score to exit (mean reversion target)
    stop_z: float = 4.0                # z-score to stop-loss (divergence blowout)
    quantity_a: int = 75               # NIFTY lot size
    quantity_b: int = 30               # BANKNIFTY lot size (different notional)
    segment: Segment = Segment.FUTURES
    cooldown_bars: int = 10            # bars to wait after closing before re-entry
    trade_start: dtime = dtime(9, 20)  # skip the opening auction chaos
    trade_end: dtime = dtime(15, 15)   # close before MIS cutoff window


class PairsMeanReversion(BaseStrategy):
    """Pairs trading on two correlated indices via z-score mean reversion."""

    def __init__(self, config: PairsConfig | None = None) -> None:
        self.config = config or PairsConfig()
        self.name = f"PairsMR_{self.config.symbol_a}_{self.config.symbol_b}"

        # Rolling price history (log prices)
        self._log_prices_a: list[float] = []
        self._log_prices_b: list[float] = []

        # Spread history
        self._spreads: list[float] = []

        # Position state (tracked via on_fill)
        self._position: int = 0   # +1 = long spread, -1 = short spread, 0 = flat
        self._cooldown: int = 0   # bars remaining in cooldown
        self._bar_count: int = 0

        # Diagnostics
        self._last_z: float = 0.0
        self._last_hedge: float = 1.0
        self._signals_generated: int = 0
        self._entries: int = 0
        self._exits: int = 0

    def on_data(self, data_slice: dict[str, TickData]) -> list[Order]:
        orders: list[Order] = []
        self._bar_count += 1

        cfg = self.config
        bar_a = data_slice.get(cfg.symbol_a)
        bar_b = data_slice.get(cfg.symbol_b)

        if bar_a is None or bar_b is None:
            return orders

        # --- Time filter ---
        bar_time = bar_a.timestamp.time()
        in_trading_window = cfg.trade_start <= bar_time <= cfg.trade_end

        # --- Accumulate log prices ---
        lp_a = math.log(bar_a.close)
        lp_b = math.log(bar_b.close)
        self._log_prices_a.append(lp_a)
        self._log_prices_b.append(lp_b)

        # --- Not enough history yet ---
        if len(self._log_prices_a) < cfg.lookback:
            return orders

        # --- Trim to lookback window ---
        window_a = self._log_prices_a[-cfg.lookback:]
        window_b = self._log_prices_b[-cfg.lookback:]

        # --- Compute rolling hedge ratio (OLS: A = hedge * B + intercept) ---
        hedge = self._ols_slope(window_b, window_a)
        self._last_hedge = hedge

        # --- Compute spread and z-score ---
        spread = lp_a - hedge * lp_b
        self._spreads.append(spread)

        if len(self._spreads) < cfg.lookback:
            return orders

        window_spread = self._spreads[-cfg.lookback:]
        mean_s = sum(window_spread) / len(window_spread)
        var_s = sum((s - mean_s) ** 2 for s in window_spread) / len(window_spread)
        std_s = math.sqrt(var_s) if var_s > 0 else 1e-9

        z = (spread - mean_s) / std_s
        self._last_z = z

        # --- Cooldown ---
        if self._cooldown > 0:
            self._cooldown -= 1
            # Still allow exits during cooldown
            if self._position == 0:
                return orders

        # --- End-of-day flatten (before MIS cutoff) ---
        if bar_time >= cfg.trade_end and self._position != 0:
            orders.extend(self._close_orders(bar_a, bar_b))
            return orders

        # --- Entry signals ---
        if self._position == 0 and in_trading_window:
            if z > cfg.entry_z:
                # Spread too wide: short A, long B (expect reversion down)
                orders.extend(self._enter_short_spread(bar_a, bar_b))
            elif z < -cfg.entry_z:
                # Spread too narrow: long A, short B (expect reversion up)
                orders.extend(self._enter_long_spread(bar_a, bar_b))

        # --- Exit signals ---
        elif self._position != 0:
            should_exit = False

            # Mean reversion exit
            if self._position == 1 and z >= -cfg.exit_z:
                should_exit = True
            elif self._position == -1 and z <= cfg.exit_z:
                should_exit = True

            # Stop-loss: spread diverging further
            if self._position == 1 and z < -cfg.stop_z:
                should_exit = True
            elif self._position == -1 and z > cfg.stop_z:
                should_exit = True

            if should_exit:
                orders.extend(self._close_orders(bar_a, bar_b))

        return orders

    def on_fill(self, order: Order) -> None:
        """Track position state from fills.

        Only the A-leg fill drives state transitions.  B-leg fills are
        ignored — both legs are always emitted atomically by on_data().
        """
        cfg = self.config

        if order.symbol != cfg.symbol_a:
            return

        prev = self._position
        if order.side == Side.BUY:
            self._position = 1 if self._position == 0 else 0
        else:
            self._position = -1 if self._position == 0 else 0

        # If position just went flat, start cooldown
        if prev != 0 and self._position == 0:
            self._cooldown = cfg.cooldown_bars
            self._exits += 1

    # ------------------------------------------------------------------
    # Order construction helpers
    # ------------------------------------------------------------------

    def _enter_long_spread(
        self, bar_a: TickData, bar_b: TickData
    ) -> list[Order]:
        """Long spread = buy A, sell B."""
        cfg = self.config
        self._signals_generated += 1
        self._entries += 1
        return [
            Order(
                symbol=cfg.symbol_a,
                side=Side.BUY,
                order_type=OrderType.MARKET,
                quantity=cfg.quantity_a,
                segment=cfg.segment,
                timestamp=bar_a.timestamp,
                tag=f"PAIRS_ENTRY_LONG_Z={self._last_z:.2f}",
            ),
            Order(
                symbol=cfg.symbol_b,
                side=Side.SELL,
                order_type=OrderType.MARKET,
                quantity=cfg.quantity_b,
                segment=cfg.segment,
                timestamp=bar_b.timestamp,
                tag=f"PAIRS_ENTRY_LONG_Z={self._last_z:.2f}",
            ),
        ]

    def _enter_short_spread(
        self, bar_a: TickData, bar_b: TickData
    ) -> list[Order]:
        """Short spread = sell A, buy B."""
        cfg = self.config
        self._signals_generated += 1
        self._entries += 1
        return [
            Order(
                symbol=cfg.symbol_a,
                side=Side.SELL,
                order_type=OrderType.MARKET,
                quantity=cfg.quantity_a,
                segment=cfg.segment,
                timestamp=bar_a.timestamp,
                tag=f"PAIRS_ENTRY_SHORT_Z={self._last_z:.2f}",
            ),
            Order(
                symbol=cfg.symbol_b,
                side=Side.BUY,
                order_type=OrderType.MARKET,
                quantity=cfg.quantity_b,
                segment=cfg.segment,
                timestamp=bar_b.timestamp,
                tag=f"PAIRS_ENTRY_SHORT_Z={self._last_z:.2f}",
            ),
        ]

    def _close_orders(
        self, bar_a: TickData, bar_b: TickData
    ) -> list[Order]:
        """Close current position — reverse both legs."""
        cfg = self.config
        if self._position == 1:
            # Was long A, short B -> sell A, buy B
            side_a, side_b = Side.SELL, Side.BUY
        elif self._position == -1:
            # Was short A, long B -> buy A, sell B
            side_a, side_b = Side.BUY, Side.SELL
        else:
            return []

        return [
            Order(
                symbol=cfg.symbol_a,
                side=side_a,
                order_type=OrderType.MARKET,
                quantity=cfg.quantity_a,
                segment=cfg.segment,
                timestamp=bar_a.timestamp,
                tag=f"PAIRS_EXIT_Z={self._last_z:.2f}",
            ),
            Order(
                symbol=cfg.symbol_b,
                side=side_b,
                order_type=OrderType.MARKET,
                quantity=cfg.quantity_b,
                segment=cfg.segment,
                timestamp=bar_b.timestamp,
                tag=f"PAIRS_EXIT_Z={self._last_z:.2f}",
            ),
        ]

    # ------------------------------------------------------------------
    # Math utilities
    # ------------------------------------------------------------------

    @staticmethod
    def _ols_slope(x: list[float], y: list[float]) -> float:
        """Simple OLS regression slope: y = slope * x + intercept.

        Returns slope (the hedge ratio).
        """
        n = len(x)
        if n < 2:
            return 1.0

        mean_x = sum(x) / n
        mean_y = sum(y) / n

        num = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
        den = sum((xi - mean_x) ** 2 for xi in x)

        if abs(den) < 1e-12:
            return 1.0

        return num / den

    def diagnostics(self) -> dict:
        """Current state snapshot for debugging."""
        return {
            "name": self.name,
            "position": self._position,
            "last_z": round(self._last_z, 4),
            "last_hedge": round(self._last_hedge, 6),
            "bars_processed": self._bar_count,
            "signals_generated": self._signals_generated,
            "entries": self._entries,
            "exits": self._exits,
            "spread_history_len": len(self._spreads),
        }
