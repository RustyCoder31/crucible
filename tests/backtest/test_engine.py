"""Tests for the backtest engine (Phase 2, step 3).

The non-negotiable one: an order decided on bar t must fill at bar t+1's OPEN,
never on bar t itself (next-bar-open; the Phase-2 anti-lookahead guarantee).
"""

import pandas as pd
import pytest

from quant.backtest.cost import CostModel
from quant.backtest.engine import run_backtest
from quant.data.handler import DataHandler


def _handler(opens, closes):
    n = len(opens)
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    highs = [max(o, c) + 1 for o, c in zip(opens, closes, strict=True)]
    lows = [min(o, c) - 1 for o, c in zip(opens, closes, strict=True)]
    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": [10.0] * n},
        index=idx,
    )
    df.index.name = "open_time"
    return DataHandler(df, "1min")


class GoLongOnce:
    """Target +1 on the first bar, then hold."""

    def __init__(self):
        self.done = False

    def on_bar(self, event):
        if not self.done:
            self.done = True
            return 1.0
        return None


class BuyAndHold:
    def on_bar(self, event):
        return 1.0


class Flat:
    def on_bar(self, event):
        return None


class LongThenFlat:
    def __init__(self):
        self.calls = 0

    def on_bar(self, event):
        self.calls += 1
        if self.calls == 1:
            return 1.0
        if self.calls == 2:
            return 0.0
        return None


class DecideOnlyOnLastBar:
    def __init__(self, n):
        self.n = n
        self.calls = 0

    def on_bar(self, event):
        self.calls += 1
        return 1.0 if self.calls == self.n else None


def test_flat_strategy_keeps_initial_equity_and_no_trades():
    res = run_backtest(
        _handler([100, 101, 102], [100.5, 101.5, 102.5]), Flat(), initial_cash=100_000
    )
    assert res.trades == []
    assert (res.equity == 100_000).all()


def test_order_fills_at_next_bar_open_not_same_bar():
    h = _handler([100, 101, 102], [100.5, 101.5, 102.5])
    res = run_backtest(h, GoLongOnce(), initial_cash=100_000)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.price == 101  # bar 1's OPEN, not bar 0's anything
    assert t.timestamp == pd.Timestamp("2024-01-01 00:01:00", tz="UTC")
    assert t.quantity == 1
    assert res.portfolio.position == 1
    assert res.equity.iloc[0] == 100_000  # bar 0: decided but not yet filled


def test_buy_and_hold_equity_is_exact_with_zero_costs():
    h = _handler([100, 101, 102], [100.5, 101.5, 102.5])
    zero = CostModel(taker_fee_bps=0.0, maker_fee_bps=0.0, slippage_bps=0.0)
    res = run_backtest(h, BuyAndHold(), initial_cash=100_000, cost_model=zero)
    # fill 1 unit @ bar1 open (101): cash 99_899, position 1
    # final equity @ bar2 close (102.5) = 99_899 + 102.5 = 100_001.5
    assert res.equity.iloc[-1] == 100_001.5
    assert res.portfolio.position == 1


def test_long_then_flat_round_trips_to_zero_position():
    h = _handler([100, 101, 102, 103], [100.5, 101.5, 102.5, 103.5])
    res = run_backtest(h, LongThenFlat(), initial_cash=100_000)
    assert len(res.trades) == 2  # +1 at bar1 open, -1 at bar2 open
    assert res.trades[0].quantity == 1
    assert res.trades[1].quantity == -1
    assert res.portfolio.position == 0


def test_last_bar_decision_never_fills():
    h = _handler([100, 101, 102], [100.5, 101.5, 102.5])
    res = run_backtest(h, DecideOnlyOnLastBar(3), initial_cash=100_000)
    assert res.trades == []  # no next bar to fill on
    assert res.portfolio.position == 0


def test_equity_curve_matches_bar_count_and_index():
    h = _handler([100, 101, 102], [100.5, 101.5, 102.5])
    res = run_backtest(h, Flat())
    assert len(res.equity) == 3
    assert str(res.equity.index.tz) == "UTC"


def test_maker_fills_use_the_maker_fee():
    h = _handler([100, 101], [100.5, 101.5])
    cm = CostModel(taker_fee_bps=10.0, maker_fee_bps=2.0)
    res = run_backtest(h, GoLongOnce(), cost_model=cm, maker=True)
    assert len(res.trades) == 1
    assert res.trades[0].cost == pytest.approx(101 * 2e-4)  # maker 2 bps, not taker 10


class _TinyDrift:
    def __init__(self):
        self.calls = 0

    def on_bar(self, event):
        self.calls += 1
        if self.calls == 1:
            return 1.0
        if self.calls == 2:
            return 1.0 + 5e-10  # below the 1e-9 trade tolerance
        return None


def test_no_phantom_trade_below_delta_tolerance():
    h = _handler([100, 101, 102], [100.5, 101.5, 102.5])
    res = run_backtest(h, _TinyDrift())
    assert len(res.trades) == 1  # the sub-tolerance re-target produced no phantom trade
