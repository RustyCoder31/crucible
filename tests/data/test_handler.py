"""Tests for DataHandler.stream() (Phase 1, step 4) — the anti-lookahead core.

The non-negotiable guarantee: when consuming bar N, the future (bar N+1..end)
must be structurally invisible. These tests fail if lookahead ever creeps in.
"""

import pytest

from quant.data.binance import parse_klines
from quant.data.handler import BarEvent, DataHandler
from quant.data.validate import DataValidationError


def _frame(n=5):
    base = 1704067200000  # 2024-01-01T00:00:00Z in ms
    # 12 fields: open_time, o, h, l, c, volume, close_time, quote_vol, n_trades, tbb, tbq, ignore
    raw = [
        [
            base + i * 60000,
            "1",
            "2",
            "0.5",
            str(1.0 + i),
            str(10.0 + i),
            base + i * 60000 + 59999,
            "1",
            1,
            "1",
            "1",
            "0",
        ]
        for i in range(n)
    ]
    return parse_klines(raw)


def test_stream_yields_all_bars_in_chronological_order():
    h = DataHandler(_frame(5), "1min")
    events = list(h.stream())
    assert len(events) == 5
    ts = [e.timestamp for e in events]
    assert ts == sorted(ts)
    assert all(isinstance(e, BarEvent) for e in events)


def test_history_grows_by_one_and_ends_at_current_bar():
    h = DataHandler(_frame(5), "1min")
    for i, e in enumerate(h.stream()):
        assert len(e.history) == i + 1
        assert e.history.index[-1] == e.timestamp
        assert e.history.index.max() == e.timestamp


def test_cannot_see_future_bars():
    frame = _frame(5)
    events = list(DataHandler(frame, "1min").stream())
    for i, e in enumerate(events[:-1]):
        future_ts = frame.index[i + 1]
        assert future_ts not in e.history.index  # the future is not present
        assert e.history.index.max() < future_ts  # history never reaches ahead


def test_current_bar_matches_source():
    frame = _frame(5)
    for i, e in enumerate(DataHandler(frame, "1min").stream()):
        assert e.bar["close"] == frame["close"].iloc[i]


def test_len_reports_bar_count():
    assert len(DataHandler(_frame(7), "1min")) == 7


def test_constructor_rejects_non_monotonic_index():
    reversed_frame = _frame(5).iloc[::-1]  # descending timestamps
    with pytest.raises(DataValidationError, match="monotonic"):
        DataHandler(reversed_frame, "1min")
