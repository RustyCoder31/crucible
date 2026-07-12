"""Tests for portfolio accounting (Phase 2 + 2.5).

Accounting is verified INDEPENDENTLY: expected cash/position are computed from the
blotter by a separate formula and compared to what fill() maintained. These can
actually FAIL if fill() is wrong (unlike asserting equity() against its own
definition, which is a tautology).
"""

import pytest

from quant.backtest.cost import CostModel
from quant.backtest.portfolio import Portfolio


def test_initial_state():
    p = Portfolio(100_000)
    assert p.cash == 100_000
    assert p.position == 0
    assert p.equity(123.45) == 100_000


def test_buy_reduces_cash_and_adds_position():
    p = Portfolio(100_000)
    p.fill(price=1000, quantity=10, cost=4.0)
    assert p.position == 10
    assert p.cash == pytest.approx(100_000 - 10_000 - 4.0)


def test_equity_marks_to_market_against_independent_value():
    p = Portfolio(100_000)
    p.fill(price=1000, quantity=10, cost=0.0)  # cash -> 90_000, position 10
    assert p.equity(1010) == pytest.approx(100_100)  # 90_000 + 10*1010, computed by hand


def test_cash_reconstructs_from_blotter():
    # The REAL conservation check: cash rebuilt independently from the trade blotter
    # must match the incrementally-maintained cash. A sign/cost bug in fill() fails this.
    fills = [(1000.0, 10, 4.0), (1010.0, -4, 2.0), (990.0, -6, 3.0)]
    p = Portfolio(100_000)
    for price, qty, cost in fills:
        p.fill(price, qty, cost)
    expected_cash = 100_000 - sum(qty * price + cost for price, qty, cost in fills)
    expected_position = sum(qty for _, qty, _ in fills)
    assert p.cash == pytest.approx(expected_cash)
    assert p.position == pytest.approx(expected_position)
    assert p.total_costs == pytest.approx(9.0)


def test_round_trip_realized_pnl_net_of_costs():
    cm = CostModel(taker_fee_bps=4.0)
    p = Portfolio(100_000)
    p.fill(1000, 10, cm.trade_cost(10 * 1000))  # buy 10 @ 1000 -> 4.00 cost
    p.fill(1010, -10, cm.trade_cost(10 * 1010))  # sell 10 @ 1010 -> 4.04 cost
    assert p.position == 0
    assert p.pnl(1010) == pytest.approx(91.96)  # 10*(1010-1000) - (4.00+4.04)


def test_short_then_cover_profits_when_price_falls():
    p = Portfolio(100_000)
    p.fill(1000, -10, 4.0)
    assert p.position == -10
    p.fill(990, 10, 3.96)
    assert p.position == 0
    assert p.pnl(990) == pytest.approx(92.04)  # 10*(1000-990) - (4.0+3.96)


def test_rejects_negative_initial_cash():
    with pytest.raises(ValueError):
        Portfolio(-1)


def test_rejects_nonpositive_price():
    with pytest.raises(ValueError):
        Portfolio(100_000).fill(0, 10, 0.0)


def test_rejects_negative_cost():
    with pytest.raises(ValueError):
        Portfolio(100_000).fill(1000, 10, -1.0)


def test_rejects_nonpositive_max_leverage():
    with pytest.raises(ValueError):
        Portfolio(100_000, max_leverage=0)


def test_max_leverage_allows_within_limit():
    p = Portfolio(100_000, max_leverage=2.0)
    p.fill(1000, 100, 0.0)  # gross 100k, equity 100k -> leverage 1.0 <= 2
    assert p.position == 100


def test_max_leverage_rejects_over_limit():
    p = Portfolio(1_000, max_leverage=1.0)
    with pytest.raises(ValueError, match="max_leverage"):
        p.fill(1000, 10, 0.0)  # gross 10k on 1k equity -> leverage 10 > 1
