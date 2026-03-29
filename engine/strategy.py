"""
Strategy interface — the contract between signal generators and the engine.

Every strategy must inherit from BaseStrategy and implement on_data().
Strategies are isolated: they receive market data, emit Orders, and get
fill notifications.  They CANNOT access engine state, capital, or positions
directly.  All position tracking must be done internally via on_fill().
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from engine.entities import Order, TickData


class BaseStrategy(ABC):
    """Abstract base class for all trading strategies.

    Subclasses MUST implement:
        - on_data(data_slice) -> list[Order]

    Subclasses SHOULD implement:
        - on_fill(order) for internal position tracking

    Subclasses MAY implement:
        - on_init() for one-time setup
        - on_end() for cleanup / final logging
    """

    name: str = "Unnamed"

    @abstractmethod
    def on_data(self, data_slice: dict[str, TickData]) -> list[Order]:
        """Called once per bar with synchronised data for all symbols.

        Args:
            data_slice: {symbol: TickData} for the current timestamp.
                        For single-symbol strategies, there's one key.
                        For pairs/arb, there are multiple.

        Returns:
            A list of Order objects (may be empty).
            The engine will attempt to fill each one.
        """
        ...

    def on_fill(self, order: Order) -> None:
        """Called by the engine when an order is filled.

        Override this to maintain internal position tracking.
        Default: no-op.
        """
        pass

    def on_init(self) -> None:
        """Called once before the backtest starts.  Optional setup."""
        pass

    def on_end(self) -> None:
        """Called once after the backtest ends.  Optional cleanup."""
        pass
