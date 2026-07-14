"""Tests for PurgedKFold (Phase 3 step 2) — written BEFORE the implementation.

Scenario: 10 one-minute observations, 5 folds of 2. Most labels resolve in the
next bar, BUT observation #3 has a long holding period whose label-end (t1)
reaches into the test fold [4, 5] — so #3 MUST be purged from training. With an
embargo, the bar immediately after the test window (#6) must also be dropped.
"""

import pandas as pd
import pytest

from quant.validation.cv import PurgedKFold


def _fixtures():
    idx = pd.date_range("2024-01-01", periods=10, freq="1min", tz="UTC")
    X = pd.DataFrame({"f": range(10)}, index=idx)
    # default: each observation's label resolves at the next bar
    t1 = pd.Series(list(idx[1:]) + [idx[-1]], index=idx)
    # LEAK: obs #3 holds long — its label ends at idx[5], inside the test fold [4,5]
    t1.iloc[3] = idx[5]
    return X, t1


def test_purge_and_embargo_drop_leaking_train_indices():
    X, t1 = _fixtures()
    cv = PurgedKFold(n_splits=5, embargo_pct=0.1)  # folds of 2; embargo = 1 bar
    folds = list(cv.split(X, t1))
    # the fold whose test set is [4, 5]
    train, test = next((tr, te) for tr, te in folds if list(te) == [4, 5])
    assert 3 not in train  # PURGED: its t1 overlaps the test window
    assert 6 not in train  # EMBARGOED: the bar immediately after the test set
    assert 0 in train  # far away and safe -> kept


def test_purge_closes_exact_boundary_touches():
    # embargo OFF, so this isolates the label-boundary operators. Per Lopez de Prado
    # a train label ending exactly AT the test start (t1 == start), or a train obs
    # starting exactly AT the test's last label-end (t0 == label_end), still touches
    # the test window and must be purged. Only strictly-separated obs are safe.
    idx = pd.date_range("2024-01-01", periods=10, freq="1min", tz="UTC")
    X = pd.DataFrame({"f": range(10)}, index=idx)
    t1 = pd.Series(list(idx[1:]) + [idx[-1]], index=idx)
    t1.iloc[2] = idx[4]  # LEFT touch: obs #2's label ends exactly at test start idx[4]
    t1.iloc[5] = idx[7]  # pushes the test block's label-end out to idx[7]
    cv = PurgedKFold(n_splits=5, embargo_pct=0.0)
    train, _ = next((tr, te) for tr, te in cv.split(X, t1) if list(te) == [4, 5])
    assert 2 not in train  # left boundary touch (t1 == test start) purged
    assert 7 not in train  # right boundary touch (t0 == label-end) purged
    assert 8 in train  # strictly after the label-end -> safe, kept


def test_train_and_test_are_always_disjoint():
    X, t1 = _fixtures()
    for train, test in PurgedKFold(n_splits=5, embargo_pct=0.1).split(X, t1):
        assert set(train.tolist()).isdisjoint(set(test.tolist()))


def test_every_index_is_tested_exactly_once():
    X, t1 = _fixtures()
    tested: list[int] = []
    for _train, test in PurgedKFold(n_splits=5).split(X, t1):
        tested.extend(test.tolist())
    assert sorted(tested) == list(range(10))


def test_rejects_bad_n_splits():
    with pytest.raises(ValueError):
        PurgedKFold(n_splits=1)


def test_rejects_bad_embargo():
    with pytest.raises(ValueError):
        PurgedKFold(embargo_pct=1.0)
    with pytest.raises(ValueError):
        PurgedKFold(embargo_pct=-0.1)


def test_rejects_length_mismatch():
    X, t1 = _fixtures()
    with pytest.raises(ValueError):
        list(PurgedKFold(n_splits=5).split(X, t1.iloc[:-1]))
