"""On-disk parquet cache for klines.

The first call for a given (symbol, interval, start, end, market, limit) fetches
and writes parquet; later calls read from disk. All result-affecting params are
in the key so different queries never collide. Writes are atomic (temp + rename)
so a crash mid-write cannot leave a corrupt file that still looks valid.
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
    limit: int = 1000,
) -> Path:
    """Deterministic parquet path for a query. Same args -> same file."""
    parts = [symbol.upper(), interval, start, end, market, f"lim{limit}"]
    key = "_".join(_safe(p) for p in parts)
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
    limit: int = 1000,
    **kwargs: Any,
) -> pd.DataFrame:
    """Return klines from the parquet cache, fetching (once) on a miss.

    On a miss: fetch, write atomically (temp file + rename), then read back so
    both paths return an identical disk-round-tripped frame.
    """
    path = cache_path(cache_dir, symbol, interval, start, end, market, limit)
    if path.exists():
        return pd.read_parquet(path)
    df = fetcher(symbol, interval, start=start, end=end, market=market, limit=limit, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp)
    tmp.replace(path)  # atomic on the same filesystem
    return pd.read_parquet(path)
