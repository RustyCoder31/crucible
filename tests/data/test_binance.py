"""Tests for the Binance klines fetcher/parser (Phase 1, step 2).

Default market is USDT-M futures (fapi). Spot is available via market="spot".
No real network: pure parser tested directly, fetcher tested via a fake session.
"""

import pandas as pd
import pytest
import requests

from quant.data.binance import fetch_klines, parse_klines
from quant.data.validate import check_index

# open_time(ms), o, h, l, c, vol, close_time(ms), quote_vol, n_trades, tbb, tbq, ignore
K1 = [
    1704067200000,
    "42000.00",
    "42100.00",
    "41900.00",
    "42050.00",
    "10.5",
    1704067259999,
    "441525.0",
    100,
    "5.0",
    "210000.0",
    "0",
]
K2 = [
    1704067260000,
    "42050.00",
    "42200.00",
    "42000.00",
    "42150.00",
    "8.0",
    1704067319999,
    "337000.0",
    90,
    "4.0",
    "168000.0",
    "0",
]


class _FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")


class _FakeSession:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": params, "timeout": timeout})
        return self.response


# --- parser (pure) ---


def test_parse_klines_shape_and_types():
    df = parse_klines([K1, K2])
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 2
    assert isinstance(df.index, pd.DatetimeIndex)
    assert str(df.index.tz) == "UTC"
    assert df.index[0] == pd.Timestamp("2024-01-01T00:00:00Z")
    assert df["close"].iloc[0] == 42050.0
    assert df["volume"].iloc[1] == 8.0
    assert df["open"].dtype == float


def test_parse_klines_empty_returns_empty_utc_frame():
    df = parse_klines([])
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 0
    assert str(df.index.tz) == "UTC"


def test_parsed_frame_passes_the_validator():
    df = parse_klines([K1, K2])
    assert check_index(df.index, "1min") == []


# --- fetcher (fake session) ---


def test_fetch_defaults_to_usdt_futures_endpoint():
    fake = _FakeSession(_FakeResponse([K1, K2]))
    df = fetch_klines("btcusdt", "1m", session=fake)
    assert len(df) == 2
    call = fake.calls[0]
    assert call["url"].startswith("https://fapi.binance.com")
    assert call["url"].endswith("/fapi/v1/klines")
    assert call["params"]["symbol"] == "BTCUSDT"
    assert call["params"]["interval"] == "1m"
    assert call["timeout"] is not None


def test_fetch_spot_market_override():
    fake = _FakeSession(_FakeResponse([K1, K2]))
    fetch_klines("BTCUSDT", "1m", session=fake, market="spot")
    call = fake.calls[0]
    assert call["url"].startswith("https://api.binance.com")
    assert call["url"].endswith("/api/v3/klines")


def test_fetch_unknown_market_raises():
    fake = _FakeSession(_FakeResponse([K1, K2]))
    with pytest.raises(ValueError, match="market"):
        fetch_klines("BTCUSDT", "1m", session=fake, market="banana")


def test_fetch_sets_start_end_as_epoch_ms():
    fake = _FakeSession(_FakeResponse([K1, K2]))
    fetch_klines("BTCUSDT", "1m", start="2024-01-01", end="2024-01-01T00:02:00", session=fake)
    params = fake.calls[0]["params"]
    assert params["startTime"] == 1704067200000
    assert params["endTime"] == 1704067320000


def test_fetch_raises_on_http_error():
    fake = _FakeSession(_FakeResponse([], status=500))
    with pytest.raises(requests.HTTPError):
        fetch_klines("BTCUSDT", "1m", session=fake)
