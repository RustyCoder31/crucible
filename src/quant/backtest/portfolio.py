"""Portfolio accounting for the backtest.

Tracks cash and a signed position (long +, short -). Equity is marked to market:
``equity == cash + position * price``. That identity is verified INDEPENDENTLY in
tests (mark-to-market delta + cash reconstructed from the blotter), not by
asserting the definition against itself.

Scope notes:
- Cash/position are floats. Fine at backtest scale; a Decimal/integer-minor-unit
  ledger for penny-exact accounting over millions of fills is a Phase 4 item.
- ``max_leverage`` is an optional guard against silent over-leverage. Full margin
  and forced-liquidation modelling is Phase 4.

Costs come from ``CostModel`` and are passed into ``fill`` (single responsibility).
"""

from __future__ import annotations


class Portfolio:
    """Cash + signed position, marked to market."""

    def __init__(self, initial_cash: float, *, max_leverage: float | None = None):
        if initial_cash < 0:
            raise ValueError("initial_cash must be >= 0")
        if max_leverage is not None and max_leverage <= 0:
            raise ValueError("max_leverage must be > 0")
        self.initial_cash = float(initial_cash)
        self.cash = float(initial_cash)
        self.position = 0.0
        self.total_costs = 0.0
        self.max_leverage = max_leverage

    def fill(self, price: float, quantity: float, cost: float = 0.0) -> None:
        """Execute a signed trade: +quantity buys, -quantity sells.

        Cash pays for the trade (quantity*price) plus the cost; the position moves
        by quantity. If ``max_leverage`` is set, a fill that would push gross
        exposure beyond it (or drive equity <= 0) is rejected.
        """
        if price <= 0:
            raise ValueError("price must be positive")
        if cost < 0:
            raise ValueError("cost must be >= 0")

        new_cash = self.cash - (quantity * price + cost)
        new_position = self.position + quantity

        if self.max_leverage is not None:
            equity = new_cash + new_position * price
            gross_exposure = abs(new_position) * price
            if equity <= 0 or gross_exposure > self.max_leverage * equity:
                raise ValueError(f"fill would exceed max_leverage={self.max_leverage}")

        self.cash = new_cash
        self.position = new_position
        self.total_costs += cost

    def equity(self, price: float) -> float:
        """Mark-to-market equity at ``price``: cash + position value."""
        return self.cash + self.position * price

    def pnl(self, price: float) -> float:
        """Total PnL vs. the initial cash, marked at ``price``."""
        return self.equity(price) - self.initial_cash
