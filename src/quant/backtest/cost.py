"""Transaction cost model for the backtest.

Costs are basis points (bps) of traded notional, where 1 bp = 0.01% = 1e-4. A
backtest without costs is a lie, so every fill in the engine pays fee + slippage.

Modelling assumption: slippage is LINEAR in notional (a flat bps), i.e. it assumes
you fill at one price with no market impact regardless of size. Real slippage grows
as an order eats the book; a size/impact-aware model arrives with the Phase 5
execution engine. Until then, treat backtest costs for large orders as optimistic.

Defaults approximate Binance USDT-M perpetual futures (taker 4 bps, maker 2 bps).
Perpetual funding is a separate PnL term (Phase 5), not modelled here.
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
        """Modeled slippage cost on a trade of the given notional (linear/flat bps)."""
        return abs(notional) * self.slippage_bps * _BPS

    def trade_cost(self, notional: float, *, maker: bool = False) -> float:
        """Total cost to execute ``notional``: fee + slippage."""
        return self.fee(notional, maker=maker) + self.slippage(notional)
