"""Event-driven backtest engine.

Consumes ``DataHandler.stream()`` bar by bar. A strategy decides a target
position on bar t (seeing only history <= t); the engine executes the trade to
reach that target at bar t+1's OPEN — the next-bar-open rule (Decisions-Log,
2026-07-02) that makes the engine lookahead-safe. Fills pay costs via
``CostModel`` and update the ``Portfolio``; equity is recorded at each bar close.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from ..data.handler import BarEvent, DataHandler
from .cost import CostModel
from .portfolio import Portfolio


class Strategy(Protocol):
    def on_bar(self, event: BarEvent) -> float | None:
        """Return the desired signed target position (units), or None to hold."""
        ...


@dataclass
class Trade:
    timestamp: pd.Timestamp
    price: float
    quantity: float
    cost: float


@dataclass
class BacktestResult:
    equity: pd.Series  # marked at each bar's close, indexed by timestamp
    trades: list[Trade]
    portfolio: Portfolio


def run_backtest(
    handler: DataHandler,
    strategy: Strategy,
    *,
    initial_cash: float = 100_000.0,
    cost_model: CostModel | None = None,
) -> BacktestResult:
    """Run ``strategy`` over ``handler`` and return the equity curve + trades."""
    cost_model = cost_model or CostModel()
    portfolio = Portfolio(initial_cash)
    trades: list[Trade] = []
    times: list[pd.Timestamp] = []
    equities: list[float] = []
    pending_target: float | None = None

    for event in handler.stream():
        open_price = float(event.bar["open"])

        # Execute the target decided on the PREVIOUS bar at THIS bar's open.
        if pending_target is not None:
            delta = pending_target - portfolio.position
            if delta != 0:
                cost = cost_model.trade_cost(delta * open_price)
                portfolio.fill(open_price, delta, cost)
                trades.append(Trade(event.timestamp, open_price, delta, cost))
            pending_target = None

        # Strategy decides on THIS bar (only sees history <= now).
        target = strategy.on_bar(event)
        if target is not None:
            pending_target = target

        # Record equity marked at this bar's close.
        times.append(event.timestamp)
        equities.append(portfolio.equity(float(event.bar["close"])))

    equity = pd.Series(equities, index=pd.DatetimeIndex(times, name="timestamp"), name="equity")
    return BacktestResult(equity=equity, trades=trades, portfolio=portfolio)
