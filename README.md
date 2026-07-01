# quant-platform

> An honest, regime-conditional quant research & execution platform.
> The moat isn't the strategy — it's the **validation rigor** that proves a strategy isn't luck.

**Status:** Phase 0 — Setup (skeleton + CI). Built in public; foundation-up, test-first.

## Layers (built bottom-up)
`data → backtest+costs → validation (deflated Sharpe / CPCV / PBO) → strategies (Kalman pairs) → execution (live paper, TCA) → regime (HMM)`

## Quickstart
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
ruff check .
```

## Principles
1. Test before code. 2. No lookahead, ever. 3. Costs are never optional. 4. Honesty over returns.
