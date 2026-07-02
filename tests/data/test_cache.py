"""Tests for the parquet kline cache (Phase 1 + hardening). Fully offline."""

import pandas as pd

from quant.data.binance import parse_klines
from quant.data.cache import cache_path, get_klines
from quant.data.validate import check_index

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


def _sample():
    return parse_klines([K1, K2])


class _CountingFetcher:
    def __init__(self, df):
        self.df = df
        self.count = 0

    def __call__(self, symbol, interval, start=None, end=None, **kwargs):
        self.count += 1
        return self.df.copy()


def test_first_call_fetches_then_second_reads_cache(tmp_path):
    fetcher = _CountingFetcher(_sample())
    df1 = get_klines("BTCUSDT", "1m", cache_dir=tmp_path, fetcher=fetcher)
    df2 = get_klines("BTCUSDT", "1m", cache_dir=tmp_path, fetcher=fetcher)
    assert fetcher.count == 1
    pd.testing.assert_frame_equal(df1, df2)


def test_cache_file_is_created(tmp_path):
    fetcher = _CountingFetcher(_sample())
    get_klines("BTCUSDT", "1m", cache_dir=tmp_path, fetcher=fetcher)
    assert cache_path(tmp_path, "BTCUSDT", "1m", None, None).exists()


def test_cache_preserves_utc_index_and_passes_validator(tmp_path):
    fetcher = _CountingFetcher(_sample())
    get_klines("BTCUSDT", "1m", cache_dir=tmp_path, fetcher=fetcher)
    df = get_klines("BTCUSDT", "1m", cache_dir=tmp_path, fetcher=fetcher)
    assert str(df.index.tz) == "UTC"
    assert check_index(df.index, "1min") == []


def test_different_symbol_uses_different_files(tmp_path):
    fetcher = _CountingFetcher(_sample())
    get_klines("BTCUSDT", "1m", cache_dir=tmp_path, fetcher=fetcher)
    get_klines("ETHUSDT", "1m", cache_dir=tmp_path, fetcher=fetcher)
    assert fetcher.count == 2


def test_timestamp_params_make_a_valid_filename(tmp_path):
    fetcher = _CountingFetcher(_sample())
    get_klines("BTCUSDT", "1m", start="2024-01-01T00:00:00", cache_dir=tmp_path, fetcher=fetcher)
    assert cache_path(tmp_path, "BTCUSDT", "1m", "2024-01-01T00:00:00", None).exists()


def test_spot_and_futures_cache_separately(tmp_path):
    fetcher = _CountingFetcher(_sample())
    get_klines("BTCUSDT", "1m", cache_dir=tmp_path, fetcher=fetcher, market="futures")
    get_klines("BTCUSDT", "1m", cache_dir=tmp_path, fetcher=fetcher, market="spot")
    assert fetcher.count == 2
    assert cache_path(tmp_path, "BTCUSDT", "1m", None, None, "futures").exists()
    assert cache_path(tmp_path, "BTCUSDT", "1m", None, None, "spot").exists()


def test_different_limit_uses_different_files(tmp_path):
    fetcher = _CountingFetcher(_sample())
    get_klines("BTCUSDT", "1m", cache_dir=tmp_path, fetcher=fetcher, limit=100)
    get_klines("BTCUSDT", "1m", cache_dir=tmp_path, fetcher=fetcher, limit=1000)
    assert fetcher.count == 2  # limit is part of the key
    assert cache_path(tmp_path, "BTCUSDT", "1m", None, None, "futures", 100).exists()
    assert cache_path(tmp_path, "BTCUSDT", "1m", None, None, "futures", 1000).exists()


def test_no_tmp_file_left_after_write(tmp_path):
    fetcher = _CountingFetcher(_sample())
    get_klines("BTCUSDT", "1m", cache_dir=tmp_path, fetcher=fetcher)
    assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())
