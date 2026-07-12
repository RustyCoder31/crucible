"""Performance metrics for a backtest.

Pure functions on an equity curve (a pandas Series marked at each bar close) plus
a ``summary`` that rolls them up from a ``BacktestResult``. Sharpe uses sample
std (ddof=1) and annualizes by sqrt(periods_per_year).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .engine import BacktestResult, Trade


def total_return(equity: pd.Series) -> float:
    """Simple total return over the curve: last/first - 1."""
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def bar_returns(equity: pd.Series) -> pd.Series:
    """Per-bar simple returns (first bar dropped)."""
    return equity.pct_change().dropna()


def sharpe(equity: pd.Series, periods_per_year: float, risk_free: float = 0.0) -> float:
    """Annualized Sharpe ratio. Returns 0.0 if variance or sample size is degenerate.

    ``periods_per_year`` must match the bar frequency (e.g. 1-min bars ~ 525_600,
    daily ~ 252). ``risk_free`` is an annual rate, converted to per-bar internally.
    """
    r = bar_returns(equity)
    if len(r) < 2:
        return 0.0
    excess = r - risk_free / periods_per_year
    sd = excess.std(ddof=1)
    if sd == 0:
        return 0.0
    return float(excess.mean() / sd * (periods_per_year**0.5))


def max_drawdown(equity: pd.Series) -> float:
    """Worst peak-to-trough decline as a negative fraction (0.0 if never down)."""
    drawdown = equity / equity.cummax() - 1.0
    return float(drawdown.min())


def turnover(trades: list[Trade], initial_equity: float) -> float:
    """Total absolute notional traded, as a multiple of initial equity."""
    traded = sum(abs(t.quantity * t.price) for t in trades)
    return float(traded / initial_equity)


@dataclass
class Metrics:
    total_return: float
    sharpe: float
    max_drawdown: float
    turnover: float


def summary(result: BacktestResult, periods_per_year: float) -> Metrics:
    """Roll up all metrics from a backtest result."""
    return Metrics(
        total_return=total_return(result.equity),
        sharpe=sharpe(result.equity, periods_per_year),
        max_drawdown=max_drawdown(result.equity),
        turnover=turnover(result.trades, result.portfolio.initial_cash),
    )
