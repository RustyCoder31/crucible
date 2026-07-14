"""Probabilistic and Deflated Sharpe Ratio (Bailey & Lopez de Prado).

PSR(SR*) = Phi( (SR - SR*) * sqrt(n - 1)
                / sqrt(1 - skew*SR + (kurtosis - 1)/4 * SR**2) )
  SR       = observed per-period Sharpe;  SR* = benchmark Sharpe (default 0)
  n        = number of return observations
  skew     = gamma_3 of returns;  kurtosis = gamma_4 (normal = 3, NOT excess)
  Phi      = standard normal CDF
Negative skew and fat tails (high kurtosis) ENLARGE the denominator -> lower PSR,
even at the same raw Sharpe. That is the whole point.

DSR = PSR evaluated against SR* = the expected MAXIMUM Sharpe under N trials:
  SR* = sqrt(var_trials) * [ (1 - g) * Phi_inv(1 - 1/N)
                             + g * Phi_inv(1 - 1/(N * e)) ]
  g = Euler-Mascheroni constant (~0.5772), e = Euler number.
More trials N -> higher SR* -> the strategy must clear a higher bar -> lower DSR.
That is the multiple-testing (data-mining) correction.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from scipy.stats import kurtosis as _sp_kurtosis
from scipy.stats import norm
from scipy.stats import skew as _sp_skew

_EULER_GAMMA = 0.5772156649015329
# A std below this is float noise, not signal -> no meaningful Sharpe (matches metrics.py).
_EPS = 1e-12


def calculate_psr(
    sharpe: float,
    n_obs: int,
    skew: float,
    kurtosis: float,
    benchmark: float = 0.0,
) -> float:
    """Probability the TRUE Sharpe exceeds ``benchmark``.

    ``sharpe`` is the per-period (non-annualized) Sharpe; ``kurtosis`` is the full
    fourth moment (normal = 3, not excess).
    """
    if n_obs < 2:
        raise ValueError("n_obs must be >= 2")
    variance_term = 1.0 - skew * sharpe + ((kurtosis - 1.0) / 4.0) * sharpe**2
    if variance_term <= 0.0:
        raise ValueError("non-positive PSR variance term (degenerate skew/kurtosis)")
    z = (sharpe - benchmark) * math.sqrt(n_obs - 1) / math.sqrt(variance_term)
    return float(norm.cdf(z))


def expected_max_sharpe(n_trials: int, trials_sharpe_variance: float) -> float:
    """Expected maximum Sharpe under N independent trials (the deflation benchmark)."""
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if trials_sharpe_variance < 0.0:
        raise ValueError("trials_sharpe_variance must be >= 0")
    if n_trials == 1:
        return 0.0  # a single trial carries no multiple-testing penalty
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
    return math.sqrt(trials_sharpe_variance) * ((1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2)


def calculate_dsr(
    sharpe: float,
    n_obs: int,
    skew: float,
    kurtosis: float,
    n_trials: int,
    trials_sharpe_variance: float,
) -> float:
    """Deflated Sharpe probability: PSR against the expected-max-Sharpe benchmark."""
    benchmark = expected_max_sharpe(n_trials, trials_sharpe_variance)
    return calculate_psr(sharpe, n_obs, skew, kurtosis, benchmark=benchmark)


def psr_from_returns(returns: Sequence[float] | np.ndarray, benchmark: float = 0.0) -> float:
    """PSR straight from a per-period return series (the SAFE public entry point).

    Derives the per-period Sharpe and the return distribution's skew + FULL
    kurtosis (normal = 3) from the series itself, so an already-annualized Sharpe
    (e.g. from ``metrics.sharpe``) can never be fed into the raw ``calculate_psr``
    by mistake. ``benchmark`` is a per-period Sharpe hurdle.
    """
    r = np.asarray(returns, dtype=float)
    if r.size < 2:
        raise ValueError("need at least 2 returns")
    sd = float(r.std(ddof=1))
    if not np.isfinite(sd) or sd < _EPS:
        raise ValueError("returns have degenerate (near-zero) variance")
    sharpe = float(r.mean()) / sd
    skew = float(_sp_skew(r, bias=True))
    kurtosis = float(_sp_kurtosis(r, fisher=False, bias=True))
    return calculate_psr(sharpe, r.size, skew, kurtosis, benchmark=benchmark)


def dsr_from_returns(
    returns: Sequence[float] | np.ndarray,
    n_trials: int,
    trials_sharpe_variance: float,
) -> float:
    """DSR straight from a per-period return series: the per-period Sharpe deflated
    against the expected-max Sharpe over ``n_trials`` (same annualization-proofing
    as ``psr_from_returns``; ``trials_sharpe_variance`` is in per-period units)."""
    benchmark = expected_max_sharpe(n_trials, trials_sharpe_variance)
    return psr_from_returns(returns, benchmark=benchmark)
