"""Performance metrics for a backtest.

Pure functions on an equity curve (a pandas Series marked at each bar close) plus
``summary`` rolling them up. Sharpe uses sample std (ddof=1) and annualizes by
sqrt(periods_per_year) — and the multiplier is DERIVED from the bar interval +
venue calendar (via ``bars_per_year``) so it cannot be fat-fingered.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.intervals import interval_to_timedelta
from .engine import BacktestResult, Trade

# Variance floor: a std below this is float noise, not signal -> Sharpe = 0.0.
_EPS = 1e-12


def total_return(equity: pd.Series) -> float:
    """Simple total return over the curve: last/first - 1."""
    return float(equity.iloc[-1] / equity.iloc[0] - 1.0)


def bar_returns(equity: pd.Series) -> pd.Series:
    """Per-bar simple returns (first bar dropped)."""
    return equity.pct_change().dropna()


def bars_per_year(interval, *, hours_per_day: float = 24.0, trading_days: float = 365.0) -> float:
    """Annualization periods for a bar interval + venue calendar.

    Defaults are crypto (24/7): 1m -> 525_600, 1d -> 365. For US equities pass
    hours_per_day=6.5, trading_days=252 (1m -> 98_280). Deriving this from the
    interval removes the classic Sharpe fat-finger.
    """
    seconds = interval_to_timedelta(interval).total_seconds()
    if seconds <= 0:
        raise ValueError("interval must be positive")
    return trading_days * hours_per_day * 3600.0 / seconds


def sharpe(equity: pd.Series, periods_per_year: float, risk_free: float = 0.0) -> float:
    """Annualized Sharpe. Returns 0.0 on degenerate input (too few points, a
    non-finite return from an equity blowup, or std below the noise floor)."""
    r = bar_returns(equity)
    if len(r) < 2 or not np.isfinite(r.to_numpy()).all():
        return 0.0
    excess = r - risk_free / periods_per_year
    sd = float(excess.std(ddof=1))
    if not np.isfinite(sd) or sd < _EPS:
        return 0.0
    val = float(excess.mean()) / sd * (periods_per_year**0.5)
    return float(val) if np.isfinite(val) else 0.0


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


def summary(
    result: BacktestResult,
    *,
    periods_per_year: float | None = None,
    interval=None,
    hours_per_day: float = 24.0,
    trading_days: float = 365.0,
) -> Metrics:
    """Roll up all metrics. Pass EITHER ``periods_per_year`` OR ``interval`` (from
    which the multiplier is derived); passing both or neither is an error."""
    if (periods_per_year is None) == (interval is None):
        raise ValueError("provide exactly one of periods_per_year or interval")
    ppy = (
        periods_per_year
        if periods_per_year is not None
        else bars_per_year(interval, hours_per_day=hours_per_day, trading_days=trading_days)
    )
    return Metrics(
        total_return=total_return(result.equity),
        sharpe=sharpe(result.equity, ppy),
        max_drawdown=max_drawdown(result.equity),
        turnover=turnover(result.trades, result.portfolio.initial_cash),
    )
