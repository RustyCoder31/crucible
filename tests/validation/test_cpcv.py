"""Tests for CombinatorialPurgedKFold (Phase 3 step 3) — written BEFORE the logic.

12 one-minute bars in 6 groups of 2; hold out k=2 groups per split.
Counts: C(6,2)=15 splits, C(5,1)=5 backtest paths.
"""

from collections import Counter
from math import comb

import numpy as np
import pandas as pd
import pytest

from quant.validation.cv import CombinatorialPurgedKFold


def _fixtures(n=12):
    idx = pd.date_range("2024-01-01", periods=n, freq="1min", tz="UTC")
    X = pd.DataFrame({"f": range(n)}, index=idx)
    t1 = pd.Series(list(idx[1:]) + [idx[-1]], index=idx)
    return X, t1, idx


def test_split_and_path_counts():
    cv = CombinatorialPurgedKFold(n_groups=6, n_test_groups=2)
    assert cv.n_splits == comb(6, 2) == 15
    assert cv.n_paths == comb(5, 1) == 5
    X, t1, _ = _fixtures()
    assert len(list(cv.split(X, t1))) == 15


def test_each_split_tests_exactly_k_groups():
    X, t1, _ = _fixtures(12)  # 6 groups of 2 -> k=2 -> 4 test observations
    for _train, test in CombinatorialPurgedKFold(6, 2).split(X, t1):
        assert len(test) == 4


def test_each_group_appears_in_test_c_n1_k1_times():
    X, t1, _ = _fixtures(12)
    groups = [set(g.tolist()) for g in np.array_split(np.arange(12), 6)]
    counts: Counter = Counter()
    for _train, test in CombinatorialPurgedKFold(6, 2).split(X, t1):
        test_set = set(test.tolist())
        for gi, g in enumerate(groups):
            if g <= test_set:
                counts[gi] += 1
    assert len(counts) == 6 and all(c == comb(5, 1) for c in counts.values())


def test_train_and_test_always_disjoint():
    X, t1, _ = _fixtures(12)
    for train, test in CombinatorialPurgedKFold(6, 2).split(X, t1):
        assert set(train.tolist()).isdisjoint(test.tolist())


def test_purges_overlapping_label_across_combinations():
    X, t1, idx = _fixtures(12)
    t1.iloc[3] = idx[5]  # obs #3 (group [2,3]) holds into group [4,5]
    for train, test in CombinatorialPurgedKFold(6, 2).split(X, t1):
        if {4, 5} <= set(test.tolist()):  # whenever group [4,5] is a test group
            assert 3 not in train  # the overlapping obs must be purged


def test_rejects_bad_params():
    with pytest.raises(ValueError):
        CombinatorialPurgedKFold(n_groups=1)
    with pytest.raises(ValueError):
        CombinatorialPurgedKFold(6, 6)  # k >= N
    with pytest.raises(ValueError):
        CombinatorialPurgedKFold(6, 0)  # k < 1
    with pytest.raises(ValueError):
        CombinatorialPurgedKFold(6, 2, embargo_pct=1.0)


def test_rejects_length_mismatch():
    X, t1, _ = _fixtures(12)
    with pytest.raises(ValueError):
        list(CombinatorialPurgedKFold(6, 2).split(X, t1.iloc[:-1]))
