"""Portfolio accounting for the backtest.

Tracks cash and a signed position (long +, short -). Equity is always marked to
market: ``equity == cash + position * price``. This conservation identity is the
book's integrity check — if it ever drifts, the accounting is lying.

Costs are computed elsewhere (``CostModel``) and passed into ``fill`` — the
portfolio just does the bookkeeping (single responsibility).
"""

from __future__ import annotations


class Portfolio:
    """Cash + signed position, marked to market."""

    def __init__(self, initial_cash: float):
        if initial_cash < 0:
            raise ValueError("initial_cash must be >= 0")
        self.initial_cash = float(initial_cash)
        self.cash = float(initial_cash)
        self.position = 0.0
        self.total_costs = 0.0

    def fill(self, price: float, quantity: float, cost: float = 0.0) -> None:
        """Execute a signed trade: +quantity buys, -quantity sells.

        Cash pays for the trade (quantity*price) plus the cost; the position
        moves by quantity. Buying spends cash; selling/shorting receives it.
        """
        if price <= 0:
            raise ValueError("price must be positive")
        if cost < 0:
            raise ValueError("cost must be >= 0")
        self.cash -= quantity * price + cost
        self.position += quantity
        self.total_costs += cost

    def equity(self, price: float) -> float:
        """Mark-to-market equity at ``price``: cash + position value."""
        return self.cash + self.position * price

    def pnl(self, price: float) -> float:
        """Total PnL vs. the initial cash, marked at ``price``."""
        return self.equity(price) - self.initial_cash
