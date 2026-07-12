"""Event-driven backtest engine.

Consumes ``DataHandler.stream()`` bar by bar. A strategy decides a target position
on bar t (seeing only history <= t); the engine fills the delta to reach it at bar
t+1's OPEN — the next-bar-open rule that makes the engine lookahead-safe.

Fill assumption: a next-bar-open MARKET order, so fills are TAKER by default and
assume the full delta executes at the open price (infinite liquidity / no market
impact at that price). Set ``maker=True`` to price fills at the maker fee instead
(resting-limit approximation); per-order maker/taker + impact are Phase 5.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import pandas as pd

from ..data.handler import BarEvent, DataHandler
from .cost import CostModel
from .portfolio import Portfolio

# Below this, a target-vs-position delta is float noise, not a real trade.
_TRADE_EPS = 1e-9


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
    maker: bool = False,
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
            if abs(delta) > _TRADE_EPS:  # tolerance, not float == 0
                cost = cost_model.trade_cost(delta * open_price, maker=maker)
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
