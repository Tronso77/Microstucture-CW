"""Momentum sorting and IC-style portfolio backtests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf, OAS


def compute_momentum_signal(
    returns: pd.DataFrame,
    *,
    lookback: int = 11,
    skip: int = 1,
) -> pd.DataFrame:
    """Lagged cumulative return signal."""

    return returns.shift(skip).rolling(window=lookback).sum().dropna()


def momentum_sorting(
    returns: pd.DataFrame,
    *,
    lookback: int = 11,
    skip: int = 1,
    groups: int = 5,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Construct momentum-sorted quintile portfolios."""

    signal = compute_momentum_signal(returns, lookback=lookback, skip=skip)
    portfolios = pd.DataFrame(
        columns=[f"Portfolio {i}" for i in range(1, groups + 1)],
        dtype=float,
    )

    prev_date = None
    for date in signal.index:
        if prev_date is None:
            prev_date = date
            continue

        sorted_countries = signal.loc[prev_date].sort_values().index
        buckets = np.array_split(sorted_countries, groups)
        row = {}
        for i, members in enumerate(buckets, start=1):
            members = [m for m in members if m in returns.columns]
            if not members:
                row[f"Portfolio {i}"] = np.nan
                continue
            row[f"Portfolio {i}"] = returns.loc[date, members].mean()
        portfolios.loc[date] = row
        prev_date = date

    hml = portfolios.iloc[:, -1] - portfolios.iloc[:, 0]
    hml.name = "HML Portfolio"
    return portfolios.dropna(how="all"), hml.dropna()


@dataclass
class ICBacktestConfig:
    information_coefficient: float = 0.02
    risk_aversion: float = 4.0
    window: int = 60


def _mv_objective(alpha: np.ndarray, cov: np.ndarray, lam: float) -> Callable[[np.ndarray], float]:
    return lambda w: -(w @ alpha - lam / 2 * w @ cov @ w)


def _solve_weights(alpha: np.ndarray, cov: np.ndarray, lam: float) -> np.ndarray:
    n = len(alpha)
    objective = _mv_objective(alpha, cov, lam)
    constraints = {"type": "eq", "fun": lambda w: w.sum()}
    result = minimize(objective, np.zeros(n), constraints=constraints)
    return result.x


def _realised_returns(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    return (weights.shift(1) * returns.loc[weights.index]).sum(axis=1).dropna()


def _turnover(weights: pd.DataFrame) -> pd.Series:
    return weights.diff().abs().sum(axis=1).iloc[1:] / 2


def _const_corr_cov(window: pd.DataFrame) -> pd.DataFrame:
    corr = window.corr().to_numpy()
    mask = np.triu_indices_from(corr, k=1)
    avg_corr = corr[mask].mean()
    vol = window.std(ddof=0).to_numpy()
    cov = np.outer(vol, vol) * avg_corr
    np.fill_diagonal(cov, vol**2)
    return pd.DataFrame(cov, index=window.columns, columns=window.columns)


def _one_factor_cov(window: pd.DataFrame) -> pd.DataFrame:
    factor = window.mean(axis=1).to_numpy()
    X = np.column_stack([factor, np.ones_like(factor)])
    beta, _ = np.linalg.lstsq(X, window.to_numpy(), rcond=None)[0]
    residuals = window - np.outer(factor, beta)
    cov = np.outer(beta, beta) * factor.var(ddof=1) + np.diag(residuals.var(ddof=1))
    return pd.DataFrame(cov, index=window.columns, columns=window.columns)


def information_coefficient_backtest(
    returns: pd.DataFrame,
    momentum_signal: pd.DataFrame,
    *,
    config: ICBacktestConfig | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, pd.DataFrame | pd.Series]]]:
    """Replicate the IC-driven mean-variance backtest."""

    cfg = config or ICBacktestConfig()
    cov_models: Dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
        "Sample": lambda R: R.cov(ddof=0),
        "LedoitWolf": lambda R: pd.DataFrame(
            LedoitWolf().fit(R).covariance_, index=R.columns, columns=R.columns
        ),
        "OAS": lambda R: pd.DataFrame(
            OAS().fit(R).covariance_, index=R.columns, columns=R.columns
        ),
        "ConstCorr": _const_corr_cov,
        "SingleFactor": _one_factor_cov,
    }

    dates = returns.index[cfg.window :]
    weights = {
        name: pd.DataFrame(index=dates, columns=returns.columns, dtype=float)
        for name in cov_models
    }

    for i, date in enumerate(dates):
        window = returns.iloc[i : i + cfg.window]
        if date not in momentum_signal.index:
            continue
        signal_row = momentum_signal.loc[date]
        z_scores = (signal_row - signal_row.mean()) / signal_row.std()
        alpha = cfg.information_coefficient * window.std().mean() * z_scores
        for label, estimator in cov_models.items():
            cov = estimator(window)
            weights[label].loc[date] = _solve_weights(
                alpha.reindex(returns.columns).fillna(0).to_numpy(),
                cov.reindex(index=returns.columns, columns=returns.columns).to_numpy(),
                cfg.risk_aversion,
            )

    summary_rows = []
    details: Dict[str, Dict[str, pd.DataFrame | pd.Series]] = {}
    for label, w in weights.items():
        realised = _realised_returns(w, returns)
        turnover = _turnover(w).mean()
        mu = realised.mean() * 12
        sigma = realised.std(ddof=1) * np.sqrt(12)
        sharpe = mu / sigma if sigma > 0 else np.nan

        summary_rows.append(
            {
                "model": label,
                "mean_ann": mu,
                "vol_ann": sigma,
                "sharpe_ann": sharpe,
                "turnover": turnover,
            }
        )
        details[label] = {"returns": realised, "weights": w}

    summary = pd.DataFrame(summary_rows).set_index("model")
    return summary, details
