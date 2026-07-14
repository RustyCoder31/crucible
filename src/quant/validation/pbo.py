"""Probability of Backtest Overfitting (PBO) via CSCV (Bailey & Lopez de Prado).

Given a T x S matrix of per-observation returns (each column = one strategy
config), CSCV partitions the T rows into N groups, and for every C(N, N/2) way of
choosing N/2 groups as IN-SAMPLE (IS) with the complement as OUT-OF-SAMPLE (OOS):
  - pick the IS-best strategy n* (highest IS metric),
  - find its OOS rank; relative rank w = rank/(S+1); logit lam = ln(w/(1-w)),
PBO = fraction of combinations where lam <= 0 (the IS-best is below the OOS
median). Scale: 0 = robust edge, ~0.5 = noise, ->1 = systematic overfitting.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import rankdata


@dataclass
class PBOResult:
    pbo: float
    logits: np.ndarray
    n_combinations: int


def _sharpe_like(block: np.ndarray) -> np.ndarray:
    """Per-column Sharpe (mean/std, ddof=1); a column with no variance scores 0."""
    mean = block.mean(axis=0)
    std = block.std(axis=0, ddof=1)
    out = np.zeros_like(mean, dtype=float)
    nonzero = std > 1e-12
    out[nonzero] = mean[nonzero] / std[nonzero]
    return out


def probability_of_backtest_overfitting(
    returns_matrix: Any,
    n_groups: int = 16,
    metric: Callable[[np.ndarray], np.ndarray] | None = None,
) -> PBOResult:
    """Estimate the probability that selecting the in-sample-best config overfits.

    ``returns_matrix`` is T x S (rows = observations, columns = strategy configs).
    ``n_groups`` must be even and >= 2. ``metric`` maps a (rows x S) block to an
    S-vector of scores (default: Sharpe-like mean/std).
    """
    matrix = np.asarray(returns_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("returns_matrix must be 2D (T x S)")
    n_obs, n_strategies = matrix.shape
    if n_groups < 2 or n_groups % 2 != 0:
        raise ValueError("n_groups must be even and >= 2")
    if n_strategies < 2:
        raise ValueError("need at least 2 strategy columns")
    if n_obs < n_groups:
        raise ValueError("need at least n_groups rows")
    if metric is None:
        metric = _sharpe_like

    groups = np.array_split(np.arange(n_obs), n_groups)
    all_groups = set(range(n_groups))
    k = n_groups // 2

    logits: list[float] = []
    for combo in itertools.combinations(range(n_groups), k):
        is_rows = np.concatenate([groups[g] for g in combo])
        oos_rows = np.concatenate([groups[g] for g in sorted(all_groups - set(combo))])
        is_scores = metric(matrix[is_rows])
        oos_scores = metric(matrix[oos_rows])
        n_star = int(np.argmax(is_scores))  # the config we WOULD have picked
        rank = float(rankdata(oos_scores)[n_star])  # 1..S ascending (S = best OOS)
        w = rank / (n_strategies + 1)
        logits.append(math.log(w / (1.0 - w)))

    logit_arr = np.asarray(logits)
    pbo = float(np.mean(logit_arr <= 0.0))
    return PBOResult(pbo=pbo, logits=logit_arr, n_combinations=len(logit_arr))
