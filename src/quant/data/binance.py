"""Binance public klines fetcher and parser.

Split into a pure parser (``parse_klines``) and a thin HTTP wrapper
(``fetch_klines``). The parser holds all the logic and is tested without a
network; the wrapper is tested against a fake session. No API key is needed for
public market data.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import requests

BASE_URL = "https://api.binance.com"
KLINES_PATH = "/api/v3/klines"

# The 12 fields Binance returns per kline, in order.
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
) -> pd.DataFrame:
    """Fetch klines from Binance and return a clean OHLCV DataFrame.

    ``session`` is any object with a ``.get(url, params, timeout)`` method
    (defaults to the ``requests`` module) so tests can inject a fake. Raises via
    ``raise_for_status`` on HTTP errors — no silent failures.
    """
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

    resp = client.get(BASE_URL + KLINES_PATH, params=params, timeout=timeout)
    resp.raise_for_status()
    return parse_klines(resp.json())
