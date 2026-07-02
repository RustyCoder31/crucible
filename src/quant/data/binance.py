"""Binance public klines fetcher and parser.

Defaults to USDT-M perpetual futures (fapi) — the venue we trade, because the
pairs strategy needs shorting and execution research wants perps. Spot is
available via ``market="spot"``. The kline schema is identical across both, so
``parse_klines`` is shared. No API key is needed for public market data.

Split into a pure parser (``parse_klines``, tested without a network) and a thin
HTTP wrapper (``fetch_klines``, tested against a fake session).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import requests

# market -> (base_url, klines_path). Kline array format is identical across both.
_ENDPOINTS = {
    "spot": ("https://api.binance.com", "/api/v3/klines"),
    "futures": ("https://fapi.binance.com", "/fapi/v1/klines"),  # USDT-M perpetuals
}
DEFAULT_MARKET = "futures"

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


def _to_epoch_ms(t: Any) -> int:
    """Convert a timestamp-like value to epoch milliseconds (UTC)."""
    ts = pd.Timestamp(t)
    ts = ts.tz_localize("UTC") if ts.tz is None else ts.tz_convert("UTC")
    return ts.value // 1_000_000


def parse_klines(raw: list[list]) -> pd.DataFrame:
    """Parse Binance raw kline arrays into a clean, UTC-indexed OHLCV frame.

    Columns: open, high, low, close, volume (float64). Index: open_time as a
    tz-aware (UTC) DatetimeIndex. Returns an empty frame for empty input.
    """
    if not raw:
        return _empty_frame()
    df = pd.DataFrame(raw, columns=_RAW_COLUMNS)
    index = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    out = pd.DataFrame({c: df[c].astype("float64") for c in _OHLCV})
    out.index = pd.DatetimeIndex(index, name="open_time")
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
) -> pd.DataFrame:
    """Fetch klines from Binance (USDT-M futures by default) as a clean frame.

    ``market`` is "futures" or "spot". ``session`` is any object with a
    ``.get(url, params, timeout)`` method (defaults to ``requests``), so tests can
    inject a fake. Raises on HTTP errors via ``raise_for_status`` (no silent fail).
    """
    try:
        base_url, path = _ENDPOINTS[market]
    except KeyError:
        raise ValueError(f"unknown market {market!r}; choose from {sorted(_ENDPOINTS)}") from None

    client = session if session is not None else requests
    params: dict[str, Any] = {
        "symbol": symbol.upper(),
        "interval": interval,
        "limit": limit,
    }
    if start is not None:
        params["startTime"] = _to_epoch_ms(start)
    if end is not None:
        params["endTime"] = _to_epoch_ms(end)

    resp = client.get(base_url + path, params=params, timeout=timeout)
    resp.raise_for_status()
    return parse_klines(resp.json())
