"""On-disk parquet cache for klines.

The first call for a given (symbol, interval, start, end) fetches from the
network and writes a parquet file; later calls read from disk. This keeps the
network out of repeat runs and out of tests (via an injectable ``fetcher``).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from .binance import fetch_klines


def _safe(part: Any) -> str:
    """Make a path component safe for any filesystem (e.g. colons on Windows)."""
    return re.sub(r"[^0-9A-Za-z._-]", "_", str(part))


def cache_path(cache_dir: Any, symbol: str, interval: str, start: Any, end: Any) -> Path:
    """Deterministic parquet path for a query. Same args -> same file."""
    key = "_".join(_safe(p) for p in [symbol.upper(), interval, start, end])
    return Path(cache_dir) / f"{key}.parquet"


def get_klines(
    symbol: str,
    interval: str,
    start: Any = None,
    end: Any = None,
    *,
    cache_dir: Any,
    fetcher: Any = fetch_klines,
    **kwargs: Any,
) -> pd.DataFrame:
    """Return klines, reading from the parquet cache when present.

    On a cache miss, calls ``fetcher(symbol, interval, start=, end=, **kwargs)``,
    writes the result to parquet, then reads it back — so both the miss and hit
    paths return an identical, disk-round-tripped frame.
    """
    path = cache_path(cache_dir, symbol, interval, start, end)
    if path.exists():
        return pd.read_parquet(path)
    df = fetcher(symbol, interval, start=start, end=end, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return pd.read_parquet(path)
