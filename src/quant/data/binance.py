"""Binance public klines fetcher and parser.

Defaults to USDT-M perpetual futures (fapi). Spot via ``market="spot"``. Split
into a pure parser (``parse_klines``), a resilient single-page fetcher
(``fetch_klines``, with retry/backoff on rate limits), and a paginated range
fetcher (``fetch_klines_range``) for histories longer than one page.
"""

from __future__ import annotations

import time
from typing import Any

import pandas as pd
import requests

from .intervals import interval_to_timedelta
from .validate import DataValidationError, check_ohlcv

_ENDPOINTS = {
    "spot": ("https://api.binance.com", "/api/v3/klines"),
    "futures": ("https://fapi.binance.com", "/fapi/v1/klines"),  # USDT-M perpetuals
}
DEFAULT_MARKET = "futures"
_RETRY_STATUS = {418, 429}  # Binance: 429 rate-limited, 418 banned for ignoring 429

_RAW_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "n_trades",
    "taker_buy_base",
    "taker_buy_quote",
    "ignore",
]
_OHLCV = ["open", "high", "low", "close", "volume"]


def _empty_frame() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz="UTC", name="open_time")
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in _OHLCV}, index=idx)


def _as_utc(t: Any) -> pd.Timestamp:
    ts = pd.Timestamp(t)
    return ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")


def _to_epoch_ms(t: Any) -> int:
    return _as_utc(t).value // 1_000_000


def _retry_after(resp: Any) -> float | None:
    headers = getattr(resp, "headers", None) or {}
    val = headers.get("Retry-After")
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def parse_klines(raw: list[list]) -> pd.DataFrame:
    """Parse Binance raw kline arrays into a clean, validated UTC OHLCV frame."""
    if not raw:
        return _empty_frame()
    n = len(_RAW_COLUMNS)
    if any(len(row) != n for row in raw):
        raise DataValidationError(f"each kline must have {n} fields (schema drift?)")
    df = pd.DataFrame(raw, columns=_RAW_COLUMNS)
    index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    out = pd.DataFrame({c: df[c].astype("float64") for c in _OHLCV})
    out.index = pd.DatetimeIndex(index, name="open_time")
    check_ohlcv(out)  # reject bad prints at the feed boundary
    return out


def fetch_klines(
    symbol: str,
    interval: str,
    start: Any = None,
    end: Any = None,
    limit: int = 1000,
    session: Any = None,
    timeout: float = 10.0,
    market: str = DEFAULT_MARKET,
    max_retries: int = 3,
    backoff: float = 0.5,
    sleep: Any = time.sleep,
) -> pd.DataFrame:
    """Fetch one page of klines, retrying with backoff on 429/418 and transient
    network errors. ``session`` is any object with ``.get(url, params, timeout)``.
    """
    try:
        base_url, path = _ENDPOINTS[market]
    except KeyError:
        raise ValueError(f"unknown market {market!r}; choose from {sorted(_ENDPOINTS)}") from None

    client = session if session is not None else requests
    params: dict[str, Any] = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
    if start is not None:
        params["startTime"] = _to_epoch_ms(start)
    if end is not None:
        params["endTime"] = _to_epoch_ms(end)
    url = base_url + path

    for attempt in range(max_retries + 1):
        try:
            resp = client.get(url, params=params, timeout=timeout)
        except (requests.ConnectionError, requests.Timeout):
            if attempt >= max_retries:
                raise
            sleep(backoff * (2**attempt))
            continue
        if getattr(resp, "status_code", 200) in _RETRY_STATUS and attempt < max_retries:
            wait = _retry_after(resp)
            sleep(wait if wait is not None else backoff * (2**attempt))
            continue
        resp.raise_for_status()
        return parse_klines(resp.json())
    raise RuntimeError("unreachable: retry loop exhausted")  # pragma: no cover


def fetch_klines_range(
    symbol: str,
    interval: str,
    start: Any,
    end: Any = None,
    market: str = DEFAULT_MARKET,
    session: Any = None,
    timeout: float = 10.0,
    page_limit: int = 1000,
    _fetch: Any = None,
) -> pd.DataFrame:
    """Fetch a full date range by paging (each request caps at ~1000-1500 bars).

    Walks forward from ``start``: fetch a page, advance the cursor past the last
    bar, repeat until a short page or past ``end``. De-duplicates and sorts.
    ``_fetch`` is injectable for testing (defaults to ``fetch_klines``).
    """
    fetch = _fetch if _fetch is not None else fetch_klines
    step = interval_to_timedelta(interval)
    end_ts = _as_utc(end) if end is not None else None
    cursor: Any = _as_utc(start)

    frames: list[pd.DataFrame] = []
    while True:
        page = fetch(
            symbol,
            interval,
            start=cursor,
            end=end,
            limit=page_limit,
            session=session,
            timeout=timeout,
            market=market,
        )
        if page.empty:
            break
        frames.append(page)
        if len(page) < page_limit:
            break
        cursor = page.index[-1] + step
        if end_ts is not None and cursor > end_ts:
            break

    if not frames:
        return _empty_frame()
    out = pd.concat(frames)
    return out[~out.index.duplicated(keep="first")].sort_index()
