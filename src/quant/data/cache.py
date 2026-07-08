"""On-disk parquet cache for klines.

Keyed on the CANONICAL query (times normalized to epoch-ms) so logically-equal
inputs share one file. On a hit the cached frame is re-validated (and honors an
optional TTL); a stale/corrupt file is transparently refetched. Writes are atomic
(temp + rename) so a crash cannot leave a corrupt file that still looks valid.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import pandas as pd

from .binance import DEFAULT_MARKET, _to_epoch_ms, fetch_klines
from .validate import DataValidationError, check_index, check_ohlcv


def _safe(part: Any) -> str:
    """Make a path component safe for any filesystem (e.g. colons on Windows)."""
    return re.sub(r"[^0-9A-Za-z._-]", "_", str(part))


def _canon_time(t: Any) -> str:
    """Canonical key component: epoch-ms for a timestamp, 'none' for None."""
    return "none" if t is None else str(_to_epoch_ms(t))


def cache_path(
    cache_dir: Any,
    symbol: str,
    interval: str,
    start: Any,
    end: Any,
    market: str = DEFAULT_MARKET,
    limit: int = 1000,
) -> Path:
    """Deterministic parquet path for a query. Logically-equal args -> same file."""
    parts = [symbol.upper(), interval, _canon_time(start), _canon_time(end), market, f"lim{limit}"]
    key = "_".join(_safe(p) for p in parts)
    return Path(cache_dir) / f"{key}.parquet"


def _is_stale(path: Path, ttl: float | None) -> bool:
    if ttl is None:
        return False
    return (time.time() - path.stat().st_mtime) > ttl


def _is_valid(df: pd.DataFrame, interval: str | pd.Timedelta) -> bool:
    try:
        check_index(df.index, interval)
        check_ohlcv(df)
        return True
    except DataValidationError:
        return False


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
    ttl: float | None = None,
    validate: bool = True,
    **kwargs: Any,
) -> pd.DataFrame:
    """Return klines from the parquet cache, fetching (once) on a miss.

    A cached file is used only if it is not older than ``ttl`` (when given) and
    still passes validation; otherwise it is refetched. On a miss: fetch, write
    atomically (temp + rename), then read back.
    """
    path = cache_path(cache_dir, symbol, interval, start, end, market, limit)
    if path.exists() and not _is_stale(path, ttl):
        cached = pd.read_parquet(path)
        if not validate or _is_valid(cached, interval):
            return cached  # fresh + valid -> trust the cache

    df = fetcher(symbol, interval, start=start, end=end, market=market, limit=limit, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp)
    tmp.replace(path)  # atomic on the same filesystem
    return pd.read_parquet(path)
