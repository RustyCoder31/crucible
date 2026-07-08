"""Tests for the Binance fetcher/parser (Phase 1 + hardening). No real network."""

import pandas as pd
import pytest
import requests

from quant.data.binance import fetch_klines, fetch_klines_range, parse_klines
from quant.data.validate import DataValidationError, check_index


def _kline(t, p=100.0, v=10.0):
    # valid OHLCV around price p: open p, high p+1, low p-1, close p+0.5
    return [
        t,
        str(p),
        str(p + 1),
        str(p - 1),
        str(p + 0.5),
        str(v),
        t + 59999,
        "1",
        1,
        "1",
        "1",
        "0",
    ]


def _klines(n, start=1704067200000, step=60000):
    return [_kline(start + i * step, p=100.0 + i) for i in range(n)]


K1 = _kline(1704067200000, p=100.0)
K2 = _kline(1704067260000, p=101.0)


class _FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status
        self.headers = {}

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


class _SeqSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        return self.responses.pop(0)


class _RaiseThenOk:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        if self.calls == 1:
            raise requests.ConnectionError("boom")
        return self.response


# ---- parser ----


def test_parse_shape_and_types():
    df = parse_klines([K1, K2])
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert str(df.index.tz) == "UTC"
    assert df["open"].dtype == float
    assert len(df) == 2


def test_parse_empty_returns_empty_utc_frame():
    df = parse_klines([])
    assert len(df) == 0 and str(df.index.tz) == "UTC"


def test_parsed_frame_passes_validator():
    assert check_index(parse_klines([K1, K2]).index, "1min") == []


def test_parse_rejects_wrong_field_count():
    with pytest.raises(DataValidationError, match="fields"):
        parse_klines([[1, 2, 3]])


def test_parse_rejects_bad_ohlcv():
    bad = _kline(1704067200000, p=100.0)
    bad[2] = "1"  # high = 1, below low/close -> invalid
    with pytest.raises(DataValidationError):
        parse_klines([bad])


# ---- fetch: endpoints ----


def test_fetch_defaults_to_usdt_futures_endpoint():
    fake = _FakeSession(_FakeResponse([K1, K2]))
    df = fetch_klines("btcusdt", "1m", session=fake)
    call = fake.calls[0]
    assert len(df) == 2
    assert call["url"].startswith("https://fapi.binance.com")
    assert call["url"].endswith("/fapi/v1/klines")
    assert call["params"]["symbol"] == "BTCUSDT"


def test_fetch_spot_market_override():
    fake = _FakeSession(_FakeResponse([K1, K2]))
    fetch_klines("BTCUSDT", "1m", session=fake, market="spot")
    assert fake.calls[0]["url"].startswith("https://api.binance.com")
    assert fake.calls[0]["url"].endswith("/api/v3/klines")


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
    fake = _FakeSession(_FakeResponse([], status=400))  # client error, not retried
    with pytest.raises(requests.HTTPError):
        fetch_klines("BTCUSDT", "1m", session=fake, sleep=lambda s: None)


# ---- fetch: retry/backoff (defect #4) ----


def test_fetch_retries_on_429_then_succeeds():
    sleeps = []
    fake = _SeqSession([_FakeResponse([], status=429), _FakeResponse([K1, K2])])
    df = fetch_klines("BTCUSDT", "1m", session=fake, sleep=lambda s: sleeps.append(s))
    assert len(df) == 2
    assert fake.calls == 2
    assert len(sleeps) == 1


def test_fetch_gives_up_after_max_retries_on_429():
    fake = _SeqSession([_FakeResponse([], status=429) for _ in range(4)])
    with pytest.raises(requests.HTTPError):
        fetch_klines("BTCUSDT", "1m", session=fake, sleep=lambda s: None, max_retries=3)


def test_fetch_retries_on_connection_error():
    fake = _RaiseThenOk(_FakeResponse([K1, K2]))
    df = fetch_klines("BTCUSDT", "1m", session=fake, sleep=lambda s: None)
    assert len(df) == 2 and fake.calls == 2


# ---- pagination (defect #3) ----


class _PagedFetcher:
    def __init__(self, full, page):
        self.full = full
        self.page = page
        self.calls = 0

    def __call__(self, symbol, interval, start=None, end=None, limit=None, **kwargs):
        self.calls += 1
        start_ts = pd.Timestamp(start)
        start_ts = (
            start_ts.tz_localize("UTC") if start_ts.tz is None else start_ts.tz_convert("UTC")
        )
        return self.full[self.full.index >= start_ts].iloc[: self.page]


def test_fetch_range_paginates_and_dedupes():
    full = parse_klines(_klines(5))
    fetcher = _PagedFetcher(full, 2)
    out = fetch_klines_range("BTCUSDT", "1m", start=full.index[0], page_limit=2, _fetch=fetcher)
    assert len(out) == 5
    assert out.index.is_monotonic_increasing
    assert not out.index.has_duplicates
    assert fetcher.calls == 3


def test_retry_after_header_is_honored():
    sleeps = []
    r429 = _FakeResponse([], status=429)
    r429.headers = {"Retry-After": "2"}
    fake = _SeqSession([r429, _FakeResponse([K1, K2])])
    fetch_klines("BTCUSDT", "1m", session=fake, sleep=lambda s: sleeps.append(s))
    assert sleeps == [2.0]


def test_fetch_gives_up_on_persistent_connection_error():
    class _AlwaysDown:
        def get(self, url, params=None, timeout=None):
            raise requests.ConnectionError("down")

    with pytest.raises(requests.ConnectionError):
        fetch_klines("BTCUSDT", "1m", session=_AlwaysDown(), sleep=lambda s: None, max_retries=2)


def test_fetch_range_empty_returns_empty_frame():
    def _empty(*args, **kwargs):
        return parse_klines([])

    out = fetch_klines_range("BTCUSDT", "1m", start="2024-01-01", _fetch=_empty)
    assert len(out) == 0


def test_fetch_range_stops_at_end():
    full = parse_klines(_klines(5))
    fetcher = _PagedFetcher(full, 2)
    out = fetch_klines_range(
        "BTCUSDT", "1m", start=full.index[0], end=full.index[1], page_limit=2, _fetch=fetcher
    )
    assert len(out) == 2  # first full page, then cursor passes end -> stop
    assert fetcher.calls == 1


def test_retry_after_non_numeric_falls_back_to_backoff():
    sleeps = []
    r429 = _FakeResponse([], status=429)
    r429.headers = {"Retry-After": "Wed, 21 Oct 2025 07:28:00 GMT"}  # HTTP-date, not a number
    fake = _SeqSession([r429, _FakeResponse([K1, K2])])
    fetch_klines("BTCUSDT", "1m", session=fake, backoff=0.5, sleep=lambda s: sleeps.append(s))
    assert sleeps == [0.5]  # falls back to backoff * 2**0


# ---- int-epoch fix (2nd review, defect #1) ----


def test_as_utc_int_is_milliseconds():
    from quant.data.binance import _as_utc

    assert _as_utc(1704067200000) == pd.Timestamp("2024-01-01T00:00:00Z")


def test_fetch_accepts_int_epoch_ms_start():
    fake = _FakeSession(_FakeResponse([K1, K2]))
    fetch_klines("BTCUSDT", "1m", start=1704067200000, session=fake)
    assert fake.calls[0]["params"]["startTime"] == 1704067200000


# ---- 5xx retry ----


def test_fetch_retries_on_503_then_succeeds():
    sleeps = []
    fake = _SeqSession([_FakeResponse([], status=503), _FakeResponse([K1, K2])])
    df = fetch_klines("BTCUSDT", "1m", session=fake, sleep=lambda s: sleeps.append(s))
    assert len(df) == 2 and fake.calls == 2 and len(sleeps) == 1


# ---- proactive weight backoff ----


def test_fetch_backs_off_when_used_weight_high():
    sleeps = []
    r = _FakeResponse([K1, K2])
    r.headers = {"X-MBX-USED-WEIGHT-1M": "2300"}  # >= 0.9 * 2400
    fetch_klines(
        "BTCUSDT",
        "1m",
        session=_FakeSession(r),
        sleep=lambda s: sleeps.append(s),
        weight_cooldown=0.7,
    )
    assert sleeps == [0.7]


def test_fetch_no_backoff_when_used_weight_low():
    sleeps = []
    r = _FakeResponse([K1, K2])
    r.headers = {"X-MBX-USED-WEIGHT-1M": "10"}
    fetch_klines("BTCUSDT", "1m", session=_FakeSession(r), sleep=lambda s: sleeps.append(s))
    assert sleeps == []


# ---- pagination guards ----


def test_fetch_range_defaults_page_limit_by_market():
    class _Rec:
        def __init__(self):
            self.limits = []

        def __call__(self, symbol, interval, start=None, end=None, limit=None, **kwargs):
            self.limits.append(limit)
            return parse_klines([])  # empty -> stop after one call

    rec_f = _Rec()
    fetch_klines_range("BTCUSDT", "1m", start="2024-01-01", market="futures", _fetch=rec_f)
    assert rec_f.limits[0] == 1500
    rec_s = _Rec()
    fetch_klines_range("BTCUSDT", "1m", start="2024-01-01", market="spot", _fetch=rec_s)
    assert rec_s.limits[0] == 1000


def test_fetch_range_max_pages_guard_raises():
    from quant.data.binance import _as_utc

    class _NeverShort:
        def __call__(self, symbol, interval, start=None, end=None, limit=None, **kwargs):
            base_ms = int(_as_utc(start).value // 1_000_000)
            return parse_klines([_kline(base_ms + i * 60000, p=100.0 + i) for i in range(limit)])

    with pytest.raises(RuntimeError, match="max_pages"):
        fetch_klines_range(
            "BTCUSDT", "1m", start="2024-01-01", page_limit=2, max_pages=3, _fetch=_NeverShort()
        )


def test_as_utc_rejects_bool():
    from quant.data.binance import _as_utc

    with pytest.raises(TypeError):
        _as_utc(True)


def test_used_weight_ignores_non_numeric_header():
    sleeps = []
    r = _FakeResponse([K1, K2])
    r.headers = {"X-MBX-USED-WEIGHT-1M": "not-a-number"}
    fetch_klines("BTCUSDT", "1m", session=_FakeSession(r), sleep=lambda s: sleeps.append(s))
    assert sleeps == []
