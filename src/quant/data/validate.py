"""OHLCV timestamp/gap validation for the data layer.

Philosophy (instructions §2.3, §4): fail LOUD on structural problems, but only
*report* gaps — never invent bars by forward-filling. A trustworthy index is the
foundation the whole platform stands on.
"""

from __future__ import annotations

import pandas as pd

# A detected gap: (last_ts_before_gap, first_ts_after_gap, n_missing_bars)
Gap = tuple[pd.Timestamp, pd.Timestamp, int]


class DataValidationError(ValueError):
    """Raised when a bar index is structurally unsafe to trade or backtest on."""


def check_index(index: pd.Index, interval: str | pd.Timedelta) -> list[Gap]:
    """Validate a bar timestamp index; return any gaps found.

    Raises ``DataValidationError`` on structural issues: empty, non-DatetimeIndex,
    tz-naive, non-UTC, duplicate, or non-monotonic timestamps.

    Returns a list of ``(after, before, n_missing)`` gaps. An empty list means the
    series is contiguous at ``interval``. Gaps are reported, not repaired.
    """
    if len(index) == 0:
        raise DataValidationError("index is empty")
    if not isinstance(index, pd.DatetimeIndex):
        raise DataValidationError(f"expected a DatetimeIndex, got {type(index).__name__}")
    if index.tz is None:
        raise DataValidationError("index must be tz-aware (UTC)")
    if str(index.tz) != "UTC":
        raise DataValidationError(f"index must be UTC, got {index.tz}")
    if index.has_duplicates:
        raise DataValidationError("index has duplicate timestamps")
    if not index.is_monotonic_increasing:
        raise DataValidationError("index is not monotonic increasing")

    step = pd.to_timedelta(interval)
    if step <= pd.Timedelta(0):
        raise DataValidationError(f"interval must be positive, got {interval!r}")

    gaps: list[Gap] = []
    diffs = index[1:] - index[:-1]
    for i, diff in enumerate(diffs):
        if diff > step:
            n_missing = int(round(diff / step)) - 1
            gaps.append((index[i], index[i + 1], n_missing))
    return gaps
