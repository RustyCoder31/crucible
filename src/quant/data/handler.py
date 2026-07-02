"""DataHandler — feed OHLCV bars forward in time with NO lookahead.

The whole platform's honesty rests here. ``stream()`` yields one ``BarEvent`` per
bar, and each event exposes only ``history`` up to and INCLUDING the current bar.
The future is never placed in the object a strategy receives, so lookahead is
structurally impossible, not merely discouraged.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import pandas as pd

from .validate import check_index


@dataclass(frozen=True)
class BarEvent:
    """One step of the simulation.

    - ``timestamp``: the current bar's time.
    - ``bar``: the current OHLCV row (a Series).
    - ``history``: all bars up to and including now — never the future.
    """

    timestamp: pd.Timestamp
    bar: pd.Series
    history: pd.DataFrame


class DataHandler:
    """Wraps a validated OHLCV frame and replays it forward in time."""

    def __init__(self, frame: pd.DataFrame, interval: str | pd.Timedelta):
        # Validate structure up front; keep detected gaps visible for honesty.
        self.gaps = check_index(frame.index, interval)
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
