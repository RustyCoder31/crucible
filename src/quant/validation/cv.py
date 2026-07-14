"""Purged K-Fold cross-validation with embargo (Lopez de Prado, AFML ch. 7).

Standard K-fold leaks in finance because labels overlap in time: a training
observation whose label-end (t1) reaches into the test window has effectively
seen the future. PurgedKFold removes two leakage channels:

- **Purge:** drop any training observation whose [t0, t1] overlaps the test set.
  This needs t1 (the label-end time) per observation; the purge window is exactly
  the holding period, so a trade open 10 minutes purges 10 minutes of train.
- **Embargo:** additionally drop a buffer of bars immediately AFTER the test set
  to cut serial-correlation leakage into the right-hand training block.

Implemented standalone (no sklearn dependency) on purpose.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd


class PurgedKFold:
    """K-fold splitter with purging + embargo. ``split`` yields (train, test)
    integer-position arrays."""

    def __init__(self, n_splits: int = 5, embargo_pct: float = 0.0):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        if not 0.0 <= embargo_pct < 1.0:
            raise ValueError("embargo_pct must be in [0, 1)")
        self.n_splits = n_splits
        self.embargo_pct = embargo_pct

    def split(self, X: Any, t1: pd.Series) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield (train_indices, test_indices).

        ``t1`` is a pandas Series indexed by each observation's start time, whose
        VALUES are that observation's label-end time. Train observations whose
        label window overlaps the test set are purged; ``embargo_pct`` of bars
        after the test set are also removed.
        """
        n = len(X)
        if len(t1) != n:
            raise ValueError("X and t1 must be the same length")
        indices = np.arange(n)
        embargo = int(n * self.embargo_pct)

        for fold in np.array_split(indices, self.n_splits):
            start, stop = int(fold[0]), int(fold[-1]) + 1
            test_indices = indices[start:stop]
            test_start_time = t1.index[start]  # t0 of the test block
            test_label_end = t1.iloc[test_indices].max()  # furthest label into the future

            # Left train: labels fully resolve BEFORE the test begins.
            left = np.where((t1 <= test_start_time).to_numpy())[0]
            left = left[left < start]

            # Right train: begins after the test label window ends + the embargo.
            max_t1_idx = int(t1.index.searchsorted(test_label_end))
            right = indices[max_t1_idx + embargo :]

            train_indices = np.concatenate([left, right])
            yield train_indices, test_indices
