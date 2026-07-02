"""OHLCV validation for the data layer.

Two checks:
- ``check_index``: the timestamp index is structurally safe (UTC, monotonic, no
  duplicates, on-grid). Gaps (whole missing bars) are *reported*, never repaired.
- ``check_ohlcv``: the *values* are sane (no NaN, positive prices, non-negative
  volume, high/low bracket open/close). A prop data layer validates values, not
  just timestamps.

Philosophy (instructions §2.3, §4): fail LOUD; never invent data.
"""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from .intervals import interval_to_timedelta

Gap = tuple[pd.Timestamp, pd.Timestamp, int]
_OHLCV = ["open", "high", "low", "close", "volume"]
_PRICES = ["open", "high", "low", "close"]


class DataValidationError(ValueError):
    """Raised when data is structurally unsafe to trade or backtest on."""


def _is_utc(tz: object) -> bool:
    """True for any UTC / fixed zero-offset timezone (robust, not a string match)."""
    if tz is None:
        return False
    if str(tz) in ("UTC", "utc"):
        return True
    try:
        return tz.utcoffset(None) == timedelta(0)  # type: ignore[attr-defined]
    except Exception:
        return False


def check_index(index: pd.Index, interval: str | pd.Timedelta) -> list[Gap]:
    """Validate a bar timestamp index; return any (whole-bar) gaps found.

    Raises ``DataValidationError`` on: empty, non-DatetimeIndex, tz-naive,
    non-UTC, duplicate, non-monotonic, or off-grid (spacing not a positive
    multiple of ``interval``) timestamps. Returns ``(after, before, n_missing)``
    gaps; empty means contiguous.
    """
    if len(index) == 0:
        raise DataValidationError("index is empty")
    if not isinstance(index, pd.DatetimeIndex):
        raise DataValidationError(f"expected a DatetimeIndex, got {type(index).__name__}")
    if index.tz is None:
        raise DataValidationError("index must be tz-aware (UTC)")
    if not _is_utc(index.tz):
        raise DataValidationError(f"index must be UTC, got {index.tz}")
    if index.has_duplicates:
        raise DataValidationError("index has duplicate timestamps")
    if not index.is_monotonic_increasing:
        raise DataValidationError("index is not monotonic increasing")

    try:
        step = interval_to_timedelta(interval)
    except (ValueError, TypeError) as e:
        raise DataValidationError(f"invalid interval {interval!r}: {e}") from e
    if step <= pd.Timedelta(0):
        raise DataValidationError(f"interval must be positive, got {interval!r}")

    gaps: list[Gap] = []
    diffs = index[1:] - index[:-1]
    for i, diff in enumerate(diffs):
        ratio = diff / step
        n = int(round(ratio))
        if n < 1 or abs(ratio - n) > 1e-9:
            raise DataValidationError(
                f"bar spacing {diff} between {index[i]} and {index[i + 1]} "
                f"is not a positive multiple of {step} (off-grid)"
            )
        if n > 1:
            gaps.append((index[i], index[i + 1], n - 1))
    return gaps


def check_ohlcv(frame: pd.DataFrame) -> None:
    """Validate OHLCV *values*. Raises ``DataValidationError`` on bad data.

    Checks: required columns present; no NaN; prices strictly positive; volume
    non-negative; high == max(open,close,low) side and low == min side, i.e.
    high >= low and high/low bracket open & close.
    """
    missing = [c for c in _OHLCV if c not in frame.columns]
    if missing:
        raise DataValidationError(f"missing OHLCV columns: {missing}")
    if len(frame) == 0:
        return

    prices = frame[_PRICES]
    if prices.isna().to_numpy().any() or frame["volume"].isna().any():
        raise DataValidationError("OHLCV contains NaN")
    if (prices <= 0).to_numpy().any():
        raise DataValidationError("prices must be strictly positive")
    if (frame["volume"] < 0).any():
        raise DataValidationError("volume must be non-negative")

    hi, lo, op, cl = frame["high"], frame["low"], frame["open"], frame["close"]
    if (hi < lo).any():
        raise DataValidationError("high < low")
    if (hi < op).any() or (hi < cl).any():
        raise DataValidationError("high is below open/close")
    if (lo > op).any() or (lo > cl).any():
        raise DataValidationError("low is above open/close")
