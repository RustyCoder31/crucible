"""Tests for DataHandler.stream() (Phase 1 + hardening) — the anti-lookahead core."""

import pytest

from quant.data.binance import parse_klines
from quant.data.handler import BarEvent, DataHandler
from quant.data.validate import DataValidationError


def _kline(t, p):
    return [
        t,
        str(p),
        str(p + 1),
        str(p - 1),
        str(p + 0.5),
        "10.0",
        t + 59999,
        "1",
        1,
        "1",
        "1",
        "0",
    ]


def _frame(n=5):
    base = 1704067200000
    return parse_klines([_kline(base + i * 60000, 100.0 + i) for i in range(n)])


def test_stream_yields_all_bars_in_chronological_order():
    events = list(DataHandler(_frame(5), "1min").stream())
    assert len(events) == 5
    ts = [e.timestamp for e in events]
    assert ts == sorted(ts)
    assert all(isinstance(e, BarEvent) for e in events)


def test_history_grows_by_one_and_ends_at_current_bar():
    for i, e in enumerate(DataHandler(_frame(5), "1min").stream()):
        assert len(e.history) == i + 1
        assert e.history.index[-1] == e.timestamp


def test_cannot_see_future_bars():
    frame = _frame(5)
    events = list(DataHandler(frame, "1min").stream())
    for i, e in enumerate(events[:-1]):
        future_ts = frame.index[i + 1]
        assert future_ts not in e.history.index
        assert e.history.index.max() < future_ts


def test_current_bar_matches_source():
    frame = _frame(5)
    for i, e in enumerate(DataHandler(frame, "1min").stream()):
        assert e.bar["close"] == frame["close"].iloc[i]


def test_len_reports_bar_count():
    assert len(DataHandler(_frame(7), "1min")) == 7


def test_constructor_rejects_non_monotonic_index():
    with pytest.raises(DataValidationError, match="monotonic"):
        DataHandler(_frame(5).iloc[::-1], "1min")


def test_constructor_rejects_bad_ohlcv_values():
    frame = _frame(3).copy()
    frame.iloc[0, frame.columns.get_loc("high")] = -1.0  # invalid price
    with pytest.raises(DataValidationError):
        DataHandler(frame, "1min")
