"""Tests for the Binance<->pandas interval converter (defect #7)."""

import pandas as pd
import pytest

from quant.data.intervals import interval_to_timedelta


def test_binance_minute_code():
    assert interval_to_timedelta("1m") == pd.Timedelta("1min")


def test_binance_hour_and_day_codes():
    assert interval_to_timedelta("1h") == pd.Timedelta("1h")
    assert interval_to_timedelta("1d") == pd.Timedelta("1D")


def test_binance_week_code():
    assert interval_to_timedelta("1w") == pd.Timedelta("7D")


def test_pandas_string_passthrough():
    assert interval_to_timedelta("5min") == pd.Timedelta("5min")


def test_timedelta_passthrough():
    td = pd.Timedelta("15min")
    assert interval_to_timedelta(td) is td


def test_calendar_month_is_unsupported():
    with pytest.raises(ValueError):
        interval_to_timedelta("1M")  # not a fixed Timedelta


def test_garbage_raises():
    with pytest.raises(ValueError):
        interval_to_timedelta("banana")
