"""End-to-end reconciliation (Phase 2, step 5) — the correctness anchor.

A full backtest on a tiny hand-computed series. Every number below is derived
with pencil-and-paper; if the engine and my hand-calc ever disagree, the engine
is wrong until proven otherwise.

Scenario (initial cash 100_000, taker fee 10 bps = 0.1%, no slippage):
  bars:  open  close
    0    100    110
    1    200    210
    2    300    310
    3    400    410
  strategy: target +1 on bar 0, target 0 on bar 2.
  -> buy 1 @ bar1 open 200, cost 200*0.001 = 0.20
  -> sell 1 @ bar3 open 400, cost 400*0.001 = 0.40
  cash: 100_000 -> 99_799.80 (after buy) -> 100_199.40 (after sell)
  equity @ closes: [100_000, 100_009.80, 100_109.80, 100_199.40]
"""

import numpy as np
import pandas as pd
import pytest

from quant.backtest.cost import CostModel
from quant.backtest.engine import run_backtest
from quant.backtest.metrics import summary
from quant.data.handler import DataHandler


class _RoundTrip:
    def __init__(self):
        self.calls = 0

    def on_bar(self, event):
        self.calls += 1
        if self.calls == 1:
            return 1.0  # bar 0 -> fills bar 1 open
        if self.calls == 3:
            return 0.0  # bar 2 -> fills bar 3 open
        return None


def _handler():
    opens = [100.0, 200.0, 300.0, 400.0]
    closes = [110.0, 210.0, 310.0, 410.0]
    idx = pd.date_range("2024-01-01", periods=4, freq="1min", tz="UTC")
    df = pd.DataFrame(
        {
            "open": opens,
            "high": [max(o, c) + 1 for o, c in zip(opens, closes, strict=True)],
            "low": [min(o, c) - 1 for o, c in zip(opens, closes, strict=True)],
            "close": closes,
            "volume": [10.0] * 4,
        },
        index=idx,
    )
    df.index.name = "open_time"
    return DataHandler(df, "1min")


def test_full_backtest_reconciles_to_hand_calc():
    res = run_backtest(
        _handler(),
        _RoundTrip(),
        initial_cash=100_000,
        cost_model=CostModel(taker_fee_bps=10.0, slippage_bps=0.0),
    )

    # --- trades ---
    assert len(res.trades) == 2
    assert (res.trades[0].price, res.trades[0].quantity) == (200.0, 1.0)
    assert res.trades[0].cost == pytest.approx(0.20)
    assert (res.trades[1].price, res.trades[1].quantity) == (400.0, -1.0)
    assert res.trades[1].cost == pytest.approx(0.40)

    # --- portfolio ---
    assert res.portfolio.position == 0
    assert res.portfolio.total_costs == pytest.approx(0.60)

    # --- equity curve (marked at each close) ---
    expected = [100_000.0, 100_009.80, 100_109.80, 100_199.40]
    assert list(res.equity.to_numpy()) == pytest.approx(expected)

    # --- metrics ---
    m = summary(res, periods_per_year=252)
    assert m.total_return == pytest.approx(100_199.40 / 100_000 - 1)
    assert m.max_drawdown == pytest.approx(0.0)  # monotonic up
    assert m.turnover == pytest.approx((200 + 400) / 100_000)  # 0.006

    # Sharpe cross-checked against an independent numpy computation.
    eq = np.array(expected)
    r = eq[1:] / eq[:-1] - 1
    expected_sharpe = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert m.sharpe == pytest.approx(expected_sharpe)
