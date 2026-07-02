"""On-disk parquet cache for klines.

The first call for a given (symbol, interval, start, end, market) fetches from
the network and writes a parquet file; later calls read from disk. ``market`` is
part of the key so spot and futures data never collide silently.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from .binance import DEFAULT_MARKET, fetch_klines


def _safe(part: Any) -> str:
    """Make a path component safe for any filesystem (e.g. colons on Windows)."""
    return re.sub(r"[^0-9A-Za-z._-]", "_", str(part))


def cache_path(
    cache_dir: Any,
    symbol: str,
    interval: str,
    start: Any,
    end: Any,
    market: str = DEFAULT_MARKET,
) -> Path:
    """Deterministic parquet path for a query. Same args -> same file."""
    key = "_".join(_safe(p) for p in [symbol.upper(), interval, start, end, market])
    return Path(cache_dir) / f"{key}.parquet"


def get_klines(
    symbol: str,
    interval: str,
    start: Any = None,
    end: Any = None,
    *,
    cache_dir: Any,
    fetcher: Any = fetch_klines,
    market: str = DEFAULT_MARKET,
    **kwargs: Any,
) -> pd.DataFrame:
    """Return klines, reading from the parquet cache when present.

    On a miss, calls ``fetcher(symbol, interval, start=, end=, market=, **kwargs)``,
    writes parquet, then reads it back so both paths return an identical frame.
    """
    path = cache_path(cache_dir, symbol, interval, start, end, market)
    if path.exists():
        return pd.read_parquet(path)
    df = fetcher(symbol, interval, start=start, end=end, market=market, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return pd.read_parquet(path)
