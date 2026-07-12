"""Transaction cost model for the backtest.

Costs are expressed in basis points (bps) of traded notional, where
1 bp = 0.01% = 1e-4. A backtest without costs is a lie (instructions §2.4), so
every fill in the engine pays fee + slippage through this model.

Defaults approximate Binance USDT-M perpetual futures (taker 4 bps, maker 2 bps).
Perpetual funding is a separate PnL term handled in the portfolio, not here.
"""

from __future__ import annotations

from dataclasses import dataclass

_BPS = 1e-4  # one basis point


@dataclass(frozen=True)
class CostModel:
    """Fees + slippage as basis points of absolute traded notional."""

    taker_fee_bps: float = 4.0
    maker_fee_bps: float = 2.0
    slippage_bps: float = 0.0

    def __post_init__(self) -> None:
        for name in ("taker_fee_bps", "maker_fee_bps", "slippage_bps"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")

    def fee(self, notional: float, *, maker: bool = False) -> float:
        """Exchange fee on a trade of the given notional (sign-independent)."""
        bps = self.maker_fee_bps if maker else self.taker_fee_bps
        return abs(notional) * bps * _BPS

    def slippage(self, notional: float) -> float:
        """Modeled slippage cost on a trade of the given notional."""
        return abs(notional) * self.slippage_bps * _BPS

    def trade_cost(self, notional: float, *, maker: bool = False) -> float:
        """Total cost to execute ``notional``: fee + slippage."""
        return self.fee(notional, maker=maker) + self.slippage(notional)
