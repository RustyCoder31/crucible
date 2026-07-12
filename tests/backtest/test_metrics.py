"""Tests for performance metrics (Phase 2, step 4).

Every value is hand-computed. Sharpe uses sample std (ddof=1) and annualizes by
sqrt(periods_per_year) -- the factor people fat-finger.
"""

import pandas as pd
import pytest

from quant.backtest.engine import BacktestResult, Trade
from quant.backtest.metrics import (
    max_drawdown,
    sharpe,
    summary,
    total_return,
    turnover,
)
from quant.backtest.portfolio import Portfolio


def _series(values):
    idx = pd.date_range("2024-01-01", periods=len(values), freq="1min", tz="UTC")
    return pd.Series([float(v) for v in values], index=idx, name="equity")


def test_total_return():
    assert total_return(_series([100, 110])) == pytest.approx(0.10)


def test_max_drawdown():
    # peak 120 -> trough 90 = -25%
    assert max_drawdown(_series([100, 120, 90, 130])) == pytest.approx(-0.25)


def test_max_drawdown_zero_when_monotonic():
    assert max_drawdown(_series([100, 110, 120])) == pytest.approx(0.0)


def test_sharpe_clean_value():
    # returns = [0.10, 0.00]; mean 0.05, sample std sqrt(0.005)=0.0707107
    # sharpe = 0.05/0.0707107 * sqrt(4) = sqrt(2)
    assert sharpe(_series([100, 110, 110]), periods_per_year=4) == pytest.approx(2**0.5)


def test_sharpe_zero_when_no_variance():
    # constant returns -> std 0 -> defined as 0.0
    assert sharpe(_series([100, 110, 121]), periods_per_year=252) == 0.0


def test_sharpe_zero_when_too_few_returns():
    assert sharpe(_series([100, 110]), periods_per_year=252) == 0.0


def test_turnover():
    ts = pd.Timestamp("2024-01-01", tz="UTC")
    trades = [Trade(ts, 100.0, 1.0, 0.04), Trade(ts, 110.0, -1.0, 0.044)]
    # (|1*100| + |-1*110|) / 100_000 = 210 / 100_000
    assert turnover(trades, initial_equity=100_000) == pytest.approx(210 / 100_000)


def test_summary_from_result():
    eq = _series([100, 110, 110])
    pf = Portfolio(100_000)
    trades = [Trade(eq.index[0], 100.0, 1.0, 0.04)]
    res = BacktestResult(equity=eq, trades=trades, portfolio=pf)
    m = summary(res, periods_per_year=4)
    assert m.total_return == pytest.approx(0.10)
    assert m.sharpe == pytest.approx(2**0.5)
    assert m.max_drawdown == pytest.approx(0.0)
    assert m.turnover == pytest.approx(100 / 100_000)


def test_bars_per_year_crypto_minute():
    from quant.backtest.metrics import bars_per_year

    assert bars_per_year("1m") == pytest.approx(525_600)


def test_bars_per_year_daily_crypto():
    from quant.backtest.metrics import bars_per_year

    assert bars_per_year("1d") == pytest.approx(365)


def test_bars_per_year_equity_minute():
    from quant.backtest.metrics import bars_per_year

    assert bars_per_year("1m", hours_per_day=6.5, trading_days=252) == pytest.approx(98_280)


def test_summary_derives_multiplier_from_interval():
    eq = _series([100, 110, 110])
    pf = Portfolio(100_000)
    res = BacktestResult(equity=eq, trades=[Trade(eq.index[0], 100.0, 1.0, 0.04)], portfolio=pf)
    m_interval = summary(res, interval="1m")  # crypto 1m -> 525_600
    m_explicit = summary(res, periods_per_year=525_600)
    assert m_interval.sharpe == pytest.approx(m_explicit.sharpe)


def test_summary_requires_exactly_one_of_ppy_or_interval():
    eq = _series([100, 110, 110])
    res = BacktestResult(equity=eq, trades=[], portfolio=Portfolio(100_000))
    with pytest.raises(ValueError):
        summary(res)  # neither
    with pytest.raises(ValueError):
        summary(res, periods_per_year=4, interval="1m")  # both


def test_sharpe_near_zero_variance_does_not_explode():
    eq = _series([1_000_000.0, 1_000_000.0 + 1e-7, 1_000_000.0])  # returns below the noise floor
    assert sharpe(eq, periods_per_year=525_600) == 0.0


def test_sharpe_handles_non_finite_returns_from_blowup():
    eq = _series([100, 50, 0, 25])  # 0 -> 25 produces an inf return
    assert sharpe(eq, periods_per_year=252) == 0.0


def test_sharpe_zero_when_multiplier_non_finite():
    eq = _series([100, 110, 108, 112])
    assert sharpe(eq, periods_per_year=float("inf")) == 0.0


def test_bars_per_year_rejects_nonpositive_interval():
    from quant.backtest.metrics import bars_per_year

    with pytest.raises(ValueError):
        bars_per_year(pd.Timedelta(0))
