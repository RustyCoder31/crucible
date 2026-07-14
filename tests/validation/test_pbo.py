"""The Killer Demo for PBO (Phase 3 step 4) — written BEFORE the logic.

The engine must tell a data-mined mirage from a real edge:
- pure noise -> PBO ~ 0.5 (selection is a coin flip)
- one persistent-signal column -> PBO very low (the edge survives OOS)
"""

import numpy as np
import pytest

from quant.validation.pbo import probability_of_backtest_overfitting


def _matrices(t=600, s=10, drift=0.15, seed=42):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((t, s))
    matrix_noise = base.copy()
    matrix_signal = base.copy()
    matrix_signal[:, 0] += drift  # column 0 gets a persistent positive mean
    return matrix_noise, matrix_signal


def test_pbo_noise_vs_signal():
    matrix_noise, matrix_signal = _matrices()
    pbo_noise = probability_of_backtest_overfitting(matrix_noise, n_groups=10)
    pbo_signal = probability_of_backtest_overfitting(matrix_signal, n_groups=10)
    assert 0.3 <= pbo_noise.pbo <= 0.7  # noise selection is a coin flip
    assert pbo_signal.pbo < 0.1  # a real edge is not overfit
    assert pbo_signal.pbo < pbo_noise.pbo  # the decisive comparison


def test_pbo_requires_even_n_groups():
    m = np.random.default_rng(0).standard_normal((100, 5))
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(m, n_groups=7)  # odd


def test_pbo_requires_n_groups_at_least_two():
    m = np.random.default_rng(0).standard_normal((100, 5))
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(m, n_groups=0)


def test_pbo_rejects_non_2d_input():
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(np.zeros(100), n_groups=4)


def test_pbo_requires_at_least_two_strategies():
    m = np.random.default_rng(0).standard_normal((100, 1))
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(m, n_groups=4)


def test_pbo_requires_enough_rows():
    m = np.random.default_rng(0).standard_normal((3, 5))
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(m, n_groups=4)


def test_pbo_zero_variance_column_scores_zero():
    from quant.validation.pbo import _sharpe_like

    block = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])  # col 1 constant -> std 0
    scores = _sharpe_like(block)
    assert scores[1] == 0.0
