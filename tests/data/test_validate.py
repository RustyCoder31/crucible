"""Tests for the OHLCV timestamp/gap validator (Phase 1, step 1).

Written BEFORE the implementation (test-first, instructions §2.1).
"""

import pandas as pd
import pytest

from quant.data.validate import DataValidationError, check_index


def _utc(times):
    return pd.to_datetime(list(times), utc=True)


def test_clean_index_returns_no_gaps():
    idx = pd.date_range("2024-01-01", periods=5, freq="1min", tz="UTC")
    assert check_index(idx, "1min") == []


def test_detects_single_missing_bar():
    base = pd.date_range("2024-01-01", periods=5, freq="1min", tz="UTC")
    idx = base.delete(2)  # remove the 3rd bar -> a 1-bar gap
    gaps = check_index(idx, "1min")
    assert len(gaps) == 1
    after, before, n_missing = gaps[0]
    assert n_missing == 1
    assert after == base[1]
    assert before == base[3]


def test_detects_multi_bar_gap():
    base = pd.date_range("2024-01-01", periods=6, freq="1min", tz="UTC")
    idx = base.delete([2, 3])  # remove two consecutive bars -> a 2-bar gap
    gaps = check_index(idx, "1min")
    assert len(gaps) == 1
    assert gaps[0][2] == 2


def test_raises_on_empty_index():
    with pytest.raises(DataValidationError, match="empty"):
        check_index(_utc([]), "1min")


def test_raises_on_tz_naive_index():
    idx = pd.date_range("2024-01-01", periods=3, freq="1min")  # tz-naive
    with pytest.raises(DataValidationError, match="tz-aware"):
        check_index(idx, "1min")


def test_raises_on_non_utc_index():
    idx = pd.date_range("2024-01-01", periods=3, freq="1min", tz="US/Eastern")
    with pytest.raises(DataValidationError, match="UTC"):
        check_index(idx, "1min")


def test_raises_on_duplicate_timestamps():
    idx = _utc(["2024-01-01 00:00", "2024-01-01 00:00", "2024-01-01 00:01"])
    with pytest.raises(DataValidationError, match="duplicate"):
        check_index(idx, "1min")


def test_raises_on_non_monotonic_index():
    idx = _utc(["2024-01-01 00:02", "2024-01-01 00:00", "2024-01-01 00:01"])
    with pytest.raises(DataValidationError, match="monotonic"):
        check_index(idx, "1min")


def test_raises_on_non_datetime_index():
    with pytest.raises(DataValidationError, match="DatetimeIndex"):
        check_index(pd.Index([1, 2, 3]), "1min")


def test_raises_on_nonpositive_interval():
    idx = pd.date_range("2024-01-01", periods=3, freq="1min", tz="UTC")
    with pytest.raises(DataValidationError, match="positive"):
        check_index(idx, pd.Timedelta(0))
