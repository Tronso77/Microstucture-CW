# Microstructure Coursework (Python Edition)

This repository with notebooks
covering intraday liquidity, global equity risk, and momentum-driven
portfolio construction.

## Repo tour
- `src/microstructure/` – reusable modules for data loading, liquidity
  diagnostics, cross-country performance, and momentum/IC backtests.
- `notebooks/01_intraday_liquidity.ipynb` – limit order book cleaning,
  descriptive analytics, and volatility regressions.
- `notebooks/02_global_equities.ipynb` – annualised country stats, Sharpe/beta
  outliers, and visual dashboards.
- `notebooks/03_momentum_backtests.ipynb` – momentum quintiles, CAPM checks,
  and information coefficient mean–variance strategies.
- Raw data (`SMM921_trading_data_2025 2.csv`, `SMM921_pf_data_2025.xlsx`) kept
  at the project root for simplicity. The loaders also look inside `assets/`
  if you prefer moving them there.
- Legacy notebooks/scripts remain untouched as a reference.

## Quick start
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
jupyter notebook notebooks/01_intraday_liquidity.ipynb
```

The `pip install -e .` step registers the `microstructure` package so all
notebooks share the same helpers.
