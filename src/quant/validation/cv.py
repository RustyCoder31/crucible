"""Purged cross-validation with embargo (Lopez de Prado, AFML ch. 7 & 12).

Standard K-fold leaks in finance because labels overlap in time: a training
observation whose label-end (t1) reaches into the test window has seen the future.

- **Purge:** drop any training observation whose [t0, t1] overlaps a test block.
- **Embargo:** drop a buffer of bars immediately AFTER each test block.

The purge/embargo core is shared by ``PurgedKFold`` (one test block per fold) and
``CombinatorialPurgedKFold`` (k test blocks per split). Standalone, no sklearn.
"""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from math import comb
from typing import Any

import numpy as np
import pandas as pd


def _contiguous_blocks(sorted_indices: np.ndarray) -> list[tuple[int, int]]:
    """Split sorted integer positions into (start, end_inclusive) contiguous runs."""
    blocks: list[tuple[int, int]] = []
    run_start = prev = int(sorted_indices[0])
    for x in sorted_indices[1:]:
        x = int(x)
        if x == prev + 1:
            prev = x
        else:
            blocks.append((run_start, prev))
            run_start = prev = x
    blocks.append((run_start, prev))
    return blocks


def _purged_train_indices(t1: pd.Series, test_indices: np.ndarray, embargo: int) -> np.ndarray:
    """Train positions that are safe w.r.t. EVERY test block (purge + embargo)."""
    n = len(t1)
    positions = np.arange(n)
    keep = np.ones(n, dtype=bool)
    keep[test_indices] = False
    for start, end in _contiguous_blocks(np.sort(test_indices)):
        block_start_time = t1.index[start]
        block_label_end = t1.iloc[start : end + 1].max()
        # side="right": the first obs whose t0 is STRICTLY after the block's label-end
        # (an obs starting exactly at label_end still touches the test window -> purge).
        max_t1_idx = int(t1.index.searchsorted(block_label_end, side="right"))
        left_safe = (t1 < block_start_time).to_numpy()  # label resolves strictly before block
        right_safe = positions >= (max_t1_idx + embargo)  # starts after the block + embargo
        keep &= left_safe | right_safe
    return np.where(keep)[0]


class PurgedKFold:
    """K-fold splitter with purging + embargo (one contiguous test block per fold)."""

    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.0):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        if not 0.0 <= embargo_pct < 1.0:
            raise ValueError("embargo_pct must be in [0, 1)")
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(self, X: Any, t1: pd.Series) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = len(X)
        if len(t1) != n:
            raise ValueError("X and t1 must be the same length")
        indices = np.arange(n)
        embargo = int(n * self.embargo_pct)
        for fold in np.array_split(indices, self.n_splits):
            test_indices = indices[int(fold[0]) : int(fold[-1]) + 1]
            yield _purged_train_indices(t1, test_indices, embargo), test_indices


class CombinatorialPurgedKFold:
    """CPCV: hold out k of N groups as test, for every C(N, k) combination.

    n_splits = C(N, k) purged train/test partitions; n_paths = C(N-1, k-1) is the
    number of full-length out-of-sample backtest paths reconstructable from them.
    """

    def __init__(self, n_groups: int = 6, n_test_groups: int = 2, embargo_pct: float = 0.0):
        if n_groups < 2:
            raise ValueError("n_groups must be >= 2")
        if not 1 <= n_test_groups < n_groups:
            raise ValueError("n_test_groups must be in [1, n_groups)")
        if not 0.0 <= embargo_pct < 1.0:
            raise ValueError("embargo_pct must be in [0, 1)")
        self.n_groups = n_groups
        self.n_test_groups = n_test_groups
        self.embargo_pct = embargo_pct

    @property
    def n_splits(self) -> int:
        return comb(self.n_groups, self.n_test_groups)

    @property
    def n_paths(self) -> int:
        return comb(self.n_groups - 1, self.n_test_groups - 1)

    def split(self, X: Any, t1: pd.Series) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = len(X)
        if len(t1) != n:
            raise ValueError("X and t1 must be the same length")
        indices = np.arange(n)
        embargo = int(n * self.embargo_pct)
        groups = np.array_split(indices, self.n_groups)
        for combo in itertools.combinations(range(self.n_groups), self.n_test_groups):
            test_indices = np.sort(np.concatenate([groups[g] for g in combo]))
            yield _purged_train_indices(t1, test_indices, embargo), test_indices
