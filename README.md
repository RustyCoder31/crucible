# crucible

[![ci](https://github.com/RustyCoder31/crucible/actions/workflows/ci.yml/badge.svg)](https://github.com/RustyCoder31/crucible/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![coverage](https://img.shields.io/badge/coverage-100%25%20enforced-brightgreen)](https://github.com/RustyCoder31/crucible/actions/workflows/ci.yml)

> **Strategies go in. Most do not come out.**
> A validation-first quant research platform. The moat isn't the strategy — it's the
> **validation rigor** that proves a strategy isn't luck.

**Status:** Phase 3 complete — the validation engine is in. 166 tests, 100% line coverage, CI green.
**No edge has been demonstrated yet, and this README will say so until one is.** The tooling that would
prove or disprove an edge is what has been built so far.

## Why this exists

A backtest is trivially easy to fool yourself with. Try enough strategies and one will look excellent by
chance alone: at α = 5%, testing 100 worthless strategies gives a **99.4%** chance that at least one
appears significant. Most published backtests cannot answer "how many did you try?" — so their headline
Sharpe is uninterpretable.

This repo builds the machinery that answers it.

## What's implemented

| Layer | Module | What it does |
|---|---|---|
| Data | `quant.data` | Binance OHLCV fetch, parquet cache, timestamp/gap validation, and a `DataHandler.stream()` that makes lookahead structurally impossible rather than merely discouraged |
| Backtest | `quant.backtest` | Event-driven engine with **next-bar-open fills**, explicit fee + slippage model, cash/position/PnL accounting reconciled against hand-computed numbers |
| Validation | `quant.validation` | Probabilistic Sharpe Ratio, **Deflated** Sharpe (deflates for the number of trials), Purged K-Fold with embargo, Combinatorial Purged CV, and Probability of Backtest Overfitting via CSCV |

Next: `quant.strategies` (Kalman-filter pairs), then execution/TCA, then regime conditioning.

## Design decisions worth arguing with

- **Sharpe is per-period at every internal boundary.** PSR's variance term contains `γ₃·SR` and `SR²`, so
  feeding it an annualized Sharpe isn't "a bigger number" — it's the wrong functional form, and PSR
  saturates to 1.0. The public entry point takes a return series and derives the moments itself, so the
  units bug is unrepresentable.
- **Purging uses strict inequalities.** A training label that ends *exactly* when the test window starts
  still overlaps it. Measure-zero contact is still leakage.
- **CPCV reports paths, not splits.** `C(N,k)` splits yield only `C(N-1,k-1)` backtest paths.
- **Costs are not a post-hoc haircut.** They are charged inside the engine, on entry and on exit.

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

Coverage is treated as a floor, not a goal: 100% line coverage proves a line *ran*, not that it's *right*.
Several tests here exist specifically to catch bugs that full coverage did not.

The floor is enforced rather than aspirational — `--cov-fail-under=100` means the build fails below it,
so the badge above reports a gate the CI actually applies and not a number someone typed once.
