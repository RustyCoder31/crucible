"""Tests for PSR / DSR (Phase 3, step 1) — written BEFORE the implementation.

These assert BEHAVIOR, not just numbers: a worse return distribution lowers PSR
at the same raw Sharpe, and more trials deflate the Sharpe harder.
"""

import numpy as np
import pytest
from scipy.stats import kurtosis as sp_kurtosis
from scipy.stats import skew as sp_skew

from quant.validation.psr import (
    calculate_dsr,
    calculate_psr,
    dsr_from_returns,
    psr_from_returns,
)


def test_psr_penalizes_negative_skew_and_fat_tails():
    # Same raw Sharpe, same sample size — only the distribution shape differs.
    sharpe, n = 0.10, 1000
    normal = calculate_psr(sharpe, n, skew=0.0, kurtosis=3.0)  # gaussian
    ugly = calculate_psr(sharpe, n, skew=-1.5, kurtosis=8.0)  # neg skew, fat tails
    assert ugly < normal  # a nastier distribution is LESS trustworthy at the same Sharpe


def test_dsr_penalty_grows_with_number_of_trials():
    # Same strategy stats; only the number of strategies TRIED changes.
    sharpe, n = 0.10, 1000
    few = calculate_dsr(sharpe, n, skew=0.0, kurtosis=3.0, n_trials=5, trials_sharpe_variance=0.01)
    many = calculate_dsr(
        sharpe, n, skew=0.0, kurtosis=3.0, n_trials=500, trials_sharpe_variance=0.01
    )
    assert many < few  # more lottery tickets -> harder deflation -> lower probability


def test_psr_rises_with_more_observations():
    # More data at the same Sharpe -> more confidence the edge is real.
    assert calculate_psr(0.1, 5000, 0.0, 3.0) > calculate_psr(0.1, 100, 0.0, 3.0)


def test_psr_rejects_too_few_observations():
    with pytest.raises(ValueError):
        calculate_psr(0.1, 1, 0.0, 3.0)


def test_psr_rejects_degenerate_variance_term():
    # sharpe=2, skew=1, kurt=1 -> 1 - 1*2 + 0 = -1 <= 0
    with pytest.raises(ValueError):
        calculate_psr(2.0, 1000, 1.0, 1.0)


def test_expected_max_sharpe_rises_with_trials():
    from quant.validation.psr import expected_max_sharpe

    assert expected_max_sharpe(500, 0.01) > expected_max_sharpe(5, 0.01)


def test_expected_max_sharpe_single_trial_is_zero():
    from quant.validation.psr import expected_max_sharpe

    assert expected_max_sharpe(1, 0.01) == 0.0


def test_expected_max_sharpe_rejects_bad_inputs():
    from quant.validation.psr import expected_max_sharpe

    with pytest.raises(ValueError):
        expected_max_sharpe(0, 0.01)
    with pytest.raises(ValueError):
        expected_max_sharpe(5, -1.0)


def test_dsr_with_single_trial_equals_psr_vs_zero():
    dsr = calculate_dsr(0.1, 1000, 0.0, 3.0, n_trials=1, trials_sharpe_variance=0.01)
    assert dsr == pytest.approx(calculate_psr(0.1, 1000, 0.0, 3.0, benchmark=0.0))


def test_psr_from_returns_uses_per_period_moments():
    # The adapter must derive per-period Sharpe + skew + full kurtosis from the
    # SERIES, so an annualized Sharpe can never be fed in by mistake.
    rng = np.random.default_rng(7)
    r = rng.normal(0.001, 0.02, size=1000)
    sr = float(r.mean()) / float(r.std(ddof=1))
    sk = float(sp_skew(r, bias=True))
    ku = float(sp_kurtosis(r, fisher=False, bias=True))  # full kurtosis (normal = 3)
    assert psr_from_returns(r) == pytest.approx(calculate_psr(sr, len(r), sk, ku))


def test_psr_from_returns_rejects_annualized_style_inflation():
    # A tiny per-period edge must give a MODEST PSR — nowhere near the ~1.0 you'd
    # get by fat-fingering an annualized Sharpe into calculate_psr directly.
    rng = np.random.default_rng(11)
    r = rng.normal(0.0002, 0.02, size=2000)  # weak edge
    assert psr_from_returns(r) < 0.9


def test_psr_from_returns_rejects_degenerate_variance():
    with pytest.raises(ValueError):
        psr_from_returns(np.zeros(500))  # no variance -> no Sharpe


def test_psr_from_returns_rejects_too_few_returns():
    with pytest.raises(ValueError):
        psr_from_returns([0.01])


def test_dsr_from_returns_penalty_grows_with_trials():
    rng = np.random.default_rng(3)
    r = rng.normal(0.001, 0.02, size=1000)
    few = dsr_from_returns(r, n_trials=5, trials_sharpe_variance=0.01)
    many = dsr_from_returns(r, n_trials=500, trials_sharpe_variance=0.01)
    assert many < few  # same series, more trials tried -> harder deflation


def test_dsr_from_returns_single_trial_equals_psr_from_returns():
    rng = np.random.default_rng(5)
    r = rng.normal(0.001, 0.02, size=1000)
    assert dsr_from_returns(r, n_trials=1, trials_sharpe_variance=0.01) == pytest.approx(
        psr_from_returns(r)
    )
