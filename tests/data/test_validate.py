"""Tests for OHLCV validation (Phase 1 + hardening).

check_index (timestamps) and check_ohlcv (values). Test-first.
"""

from datetime import timedelta, timezone

import pandas as pd
import pytest

from quant.data.validate import DataValidationError, check_index, check_ohlcv


def _utc(times):
    return pd.to_datetime(list(times), utc=True)


def _ohlcv(rows):
    idx = pd.date_range("2024-01-01", periods=len(rows), freq="1min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=idx)


VALID = [(100.0, 101.0, 99.0, 100.5, 10.0), (101.0, 102.0, 100.0, 101.5, 12.0)]


# ---- check_index: structure ----


def test_clean_index_returns_no_gaps():
    idx = pd.date_range("2024-01-01", periods=5, freq="1min", tz="UTC")
    assert check_index(idx, "1min") == []


def test_binance_interval_code_also_works():
    idx = pd.date_range("2024-01-01", periods=5, freq="1min", tz="UTC")
    assert check_index(idx, "1m") == []  # "1m" (Binance) resolves to 1 minute


def test_detects_single_missing_bar():
    base = pd.date_range("2024-01-01", periods=5, freq="1min", tz="UTC")
    gaps = check_index(base.delete(2), "1min")
    assert len(gaps) == 1 and gaps[0][2] == 1


def test_detects_multi_bar_gap():
    base = pd.date_range("2024-01-01", periods=6, freq="1min", tz="UTC")
    gaps = check_index(base.delete([2, 3]), "1min")
    assert len(gaps) == 1 and gaps[0][2] == 2


def test_raises_on_empty_index():
    with pytest.raises(DataValidationError, match="empty"):
        check_index(_utc([]), "1min")


def test_raises_on_tz_naive_index():
    with pytest.raises(DataValidationError, match="tz-aware"):
        check_index(pd.date_range("2024-01-01", periods=3, freq="1min"), "1min")


def test_raises_on_non_utc_index():
    idx = pd.date_range("2024-01-01", periods=3, freq="1min", tz="US/Eastern")
    with pytest.raises(DataValidationError, match="UTC"):
        check_index(idx, "1min")


def test_accepts_fixed_zero_offset_tz():
    idx = pd.date_range("2024-01-01", periods=3, freq="1min", tz=timezone(timedelta(0)))
    assert check_index(idx, "1min") == []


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


def test_raises_on_off_grid_spacing():
    idx = _utc(["2024-01-01 00:00:00", "2024-01-01 00:01:00", "2024-01-01 00:02:30"])
    with pytest.raises(DataValidationError, match="off-grid|multiple"):
        check_index(idx, "1min")


# ---- check_ohlcv: values ----


def test_ohlcv_valid_passes():
    check_ohlcv(_ohlcv(VALID))  # no raise


def test_ohlcv_empty_passes():
    empty = pd.DataFrame(
        {c: pd.Series(dtype="float64") for c in ["open", "high", "low", "close", "volume"]}
    )
    check_ohlcv(empty)  # no raise


def test_ohlcv_rejects_missing_column():
    df = _ohlcv(VALID).drop(columns=["volume"])
    with pytest.raises(DataValidationError, match="missing"):
        check_ohlcv(df)


def test_ohlcv_rejects_nan():
    df = _ohlcv(VALID)
    df.iloc[0, df.columns.get_loc("close")] = float("nan")
    with pytest.raises(DataValidationError, match="NaN"):
        check_ohlcv(df)


def test_ohlcv_rejects_negative_price():
    df = _ohlcv([(-1.0, 101.0, 99.0, 100.5, 10.0)])
    with pytest.raises(DataValidationError, match="positive"):
        check_ohlcv(df)


def test_ohlcv_rejects_zero_price():
    df = _ohlcv([(0.0, 101.0, 99.0, 100.5, 10.0)])
    with pytest.raises(DataValidationError, match="positive"):
        check_ohlcv(df)


def test_ohlcv_rejects_negative_volume():
    df = _ohlcv([(100.0, 101.0, 99.0, 100.5, -5.0)])
    with pytest.raises(DataValidationError, match="volume"):
        check_ohlcv(df)


def test_ohlcv_rejects_high_below_low():
    df = _ohlcv([(100.0, 98.0, 99.0, 100.5, 10.0)])  # high 98 < low 99
    with pytest.raises(DataValidationError, match="high < low"):
        check_ohlcv(df)


def test_ohlcv_rejects_high_below_close():
    df = _ohlcv([(100.0, 100.2, 99.0, 100.5, 10.0)])  # high 100.2 < close 100.5
    with pytest.raises(DataValidationError, match="high is below"):
        check_ohlcv(df)


def test_ohlcv_rejects_low_above_open():
    df = _ohlcv([(100.0, 101.0, 100.5, 100.8, 10.0)])  # low 100.5 > open 100.0
    with pytest.raises(DataValidationError, match="low is above"):
        check_ohlcv(df)


def test_is_utc_none_is_false():
    from quant.data.validate import _is_utc

    assert _is_utc(None) is False


def test_is_utc_handles_tz_that_raises():
    from quant.data.validate import _is_utc

    class _BadTz:
        def utcoffset(self, _):
            raise RuntimeError("nope")

    assert _is_utc(_BadTz()) is False


def test_check_index_rejects_bad_interval_string():
    idx = pd.date_range("2024-01-01", periods=3, freq="1min", tz="UTC")
    with pytest.raises(DataValidationError, match="invalid interval"):
        check_index(idx, "banana")
