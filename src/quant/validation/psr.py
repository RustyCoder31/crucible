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

from scipy.stats import norm

_EULER_GAMMA = 0.5772156649015329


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
