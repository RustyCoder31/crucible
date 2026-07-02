"""DataHandler — feed OHLCV bars forward in time with NO lookahead.

``stream()`` yields one ``BarEvent`` per bar, exposing only ``history`` up to and
INCLUDING the current bar. The future is never in the object a strategy receives,
so lookahead is impossible by construction.

Note: ``history`` is a *view* onto the source frame (read-only by convention) - it
shares memory and must not be mutated. The anti-lookahead guarantee is about what
is visible, not about immutability of the underlying data.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

from .validate import check_index, check_ohlcv


@dataclass(frozen=True)
class BarEvent:
    """One step of the simulation.

    - ``timestamp``: the current bar's time.
    - ``bar``: the current OHLCV row (a Series).
    - ``history``: bars up to and including now (read-only by convention; never the future).
    """

    timestamp: pd.Timestamp
    bar: pd.Series
    history: pd.DataFrame


class DataHandler:
    """Wraps a validated OHLCV frame and replays it forward in time."""

    def __init__(self, frame: pd.DataFrame, interval: str | pd.Timedelta):
        # Validate structure AND values up front; keep detected gaps visible.
        self.gaps = check_index(frame.index, interval)
        check_ohlcv(frame)
        self._frame = frame

    def __len__(self) -> int:
        return len(self._frame)

    def stream(self) -> Iterator[BarEvent]:
        """Yield bars in chronological order, exposing only past + present."""
        frame = self._frame
        for i in range(len(frame)):
            yield BarEvent(
                timestamp=frame.index[i],
                bar=frame.iloc[i],
                history=frame.iloc[: i + 1],
            )
