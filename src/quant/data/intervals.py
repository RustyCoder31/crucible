"""Binance interval codes <-> pandas Timedelta.

Binance uses '1m'/'1h'/'1d'; pandas timedeltas use '1min'/'1h'/'1d'. The string
'1m' means different things in each, so we centralize the mapping here to kill
that footgun. Callers may pass either a Binance code or a pandas string/Timedelta.
"""

from __future__ import annotations

import pandas as pd

_BINANCE_TO_PANDAS = {
    "1m": "1min",
    "3m": "3min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1h",
    "2h": "2h",
    "4h": "4h",
    "6h": "6h",
    "8h": "8h",
    "12h": "12h",
    "1d": "1D",
    "3d": "3D",
    "1w": "7D",
    # "1M" (calendar month) is intentionally unsupported: not a fixed Timedelta.
}


def interval_to_timedelta(interval: str | pd.Timedelta) -> pd.Timedelta:
    """Return a fixed Timedelta for a Binance code ('1m') or pandas string ('1min').

    A Timedelta is returned unchanged. Raises ValueError for unknown or
    non-fixed intervals (e.g. '1M').
    """
    if isinstance(interval, pd.Timedelta):
        return interval
    if isinstance(interval, str) and interval in _BINANCE_TO_PANDAS:
        return pd.to_timedelta(_BINANCE_TO_PANDAS[interval])
    return pd.to_timedelta(interval)
