"""Tests for portfolio accounting (Phase 2, step 2).

Every PnL figure is hand-computed. The conservation invariant
(equity == cash + position*price) must hold at every step.
"""

import pytest

from quant.backtest.cost import CostModel
from quant.backtest.portfolio import Portfolio


def test_initial_state():
    p = Portfolio(100_000)
    assert p.cash == 100_000
    assert p.position == 0
    assert p.equity(123.45) == 100_000  # no position -> equity == cash


def test_buy_reduces_cash_and_adds_position():
    p = Portfolio(100_000)
    p.fill(price=1000, quantity=10, cost=4.0)  # buy 10 @ 1000, $4 cost
    assert p.position == 10
    assert p.cash == pytest.approx(100_000 - 10_000 - 4.0)


def test_equity_marks_to_market():
    p = Portfolio(100_000)
    p.fill(price=1000, quantity=10, cost=0.0)
    assert p.equity(1010) == pytest.approx(p.cash + 10 * 1010)


def test_conservation_invariant_holds():
    p = Portfolio(100_000)
    p.fill(price=1000, quantity=7, cost=3.0)
    for mark in (900.0, 1000.0, 1234.5):
        assert p.equity(mark) == pytest.approx(p.cash + p.position * mark)


def test_round_trip_realized_pnl_net_of_costs():
    cm = CostModel(taker_fee_bps=4.0)
    p = Portfolio(100_000)
    p.fill(1000, 10, cm.trade_cost(10 * 1000))  # buy 10 @ 1000 -> $4.00 cost
    p.fill(1010, -10, cm.trade_cost(10 * 1010))  # sell 10 @ 1010 -> $4.04 cost
    assert p.position == 0
    # PnL = 10*(1010-1000) - (4.00 + 4.04) = 91.96
    assert p.pnl(1010) == pytest.approx(91.96)
    assert p.equity(1010) == pytest.approx(100_091.96)


def test_short_then_cover_profits_when_price_falls():
    p = Portfolio(100_000)
    p.fill(1000, -10, 4.0)  # short 10 @ 1000
    assert p.position == -10
    p.fill(990, 10, 3.96)  # cover 10 @ 990
    assert p.position == 0
    # PnL = 10*(1000-990) - (4.0 + 3.96) = 92.04
    assert p.pnl(990) == pytest.approx(92.04)


def test_tracks_total_costs():
    p = Portfolio(100_000)
    p.fill(1000, 10, 4.0)
    p.fill(1010, -10, 4.04)
    assert p.total_costs == pytest.approx(8.04)


def test_rejects_negative_initial_cash():
    with pytest.raises(ValueError):
        Portfolio(-1)


def test_rejects_nonpositive_price():
    p = Portfolio(100_000)
    with pytest.raises(ValueError):
        p.fill(0, 10, 0.0)


def test_rejects_negative_cost():
    p = Portfolio(100_000)
    with pytest.raises(ValueError):
        p.fill(1000, 10, -1.0)
