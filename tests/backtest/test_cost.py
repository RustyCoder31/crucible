"""Tests for the transaction cost model (Phase 2, step 1).

Costs are in basis points (1 bp = 0.01% = 1e-4) of traded notional. Every value
below is hand-computed — this is the correctness anchor for the whole backtest.
"""

import pytest

from quant.backtest.cost import CostModel


def test_taker_fee_on_notional():
    # $10,000 * 4 bps = $4.00
    assert CostModel(taker_fee_bps=4.0).fee(10_000) == pytest.approx(4.0)


def test_maker_fee_on_notional():
    # $10,000 * 2 bps = $2.00
    assert CostModel(maker_fee_bps=2.0).fee(10_000, maker=True) == pytest.approx(2.0)


def test_slippage_on_notional():
    # $10,000 * 2 bps = $2.00
    assert CostModel(slippage_bps=2.0).slippage(10_000) == pytest.approx(2.0)


def test_trade_cost_is_fee_plus_slippage():
    # 4 bps taker + 2 bps slippage on $10,000 = $6.00
    cm = CostModel(taker_fee_bps=4.0, slippage_bps=2.0)
    assert cm.trade_cost(10_000) == pytest.approx(6.0)


def test_maker_trade_cost():
    # 2 bps maker + 1 bp slippage on $10,000 = $3.00
    cm = CostModel(maker_fee_bps=2.0, slippage_bps=1.0)
    assert cm.trade_cost(10_000, maker=True) == pytest.approx(3.0)


def test_cost_uses_absolute_notional_for_shorts():
    # Selling (negative notional) still costs the same fee.
    assert CostModel(taker_fee_bps=4.0).fee(-10_000) == pytest.approx(4.0)


def test_zero_notional_is_zero_cost():
    assert CostModel(taker_fee_bps=4.0, slippage_bps=2.0).trade_cost(0.0) == 0.0


def test_defaults_are_binance_futures_like():
    cm = CostModel()
    assert cm.taker_fee_bps == 4.0
    assert cm.maker_fee_bps == 2.0


def test_rejects_negative_fee():
    with pytest.raises(ValueError):
        CostModel(taker_fee_bps=-1.0)


def test_rejects_negative_slippage():
    with pytest.raises(ValueError):
        CostModel(slippage_bps=-1.0)
