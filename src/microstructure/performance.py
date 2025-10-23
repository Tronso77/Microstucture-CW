"""Cross-country performance analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def compute_world_benchmark(returns: pd.DataFrame) -> pd.Series:
    """Equal-weighted world return."""

    world = returns.mean(axis=1).rename("World")
    return world


def annualised_performance(
    returns: pd.DataFrame,
    *,
    include_world: bool = True,
) -> pd.DataFrame:
    """Annualised mean, volatility, and Sharpe ratio."""

    stats = pd.DataFrame(index=returns.columns)
    stats["mean_ann"] = returns.mean() * 12
    stats["vol_ann"] = returns.std(ddof=1) * np.sqrt(12)
    stats["sharpe_ann"] = stats["mean_ann"] / stats["vol_ann"]

    if include_world:
        world = compute_world_benchmark(returns)
        stats.loc["World"] = [
            world.mean() * 12,
            world.std(ddof=1) * np.sqrt(12),
            (world.mean() * 12) / (world.std(ddof=1) * np.sqrt(12)),
        ]

    return stats


def sharpe_outliers(
    sharpe: pd.Series,
    *,
    sigma: float = 2.0,
) -> pd.Index:
    """Identify Sharpe ratios outside ±sigma standard deviations."""

    mu = sharpe.mean()
    sd = sharpe.std(ddof=1)
    mask = (sharpe > mu + sigma * sd) | (sharpe < mu - sigma * sd)
    return sharpe[mask].index


def beta_vs_world(
    returns: pd.DataFrame,
    world: pd.Series | None = None,
) -> pd.Series:
    """Estimate country betas against the world factor via OLS."""

    if world is None:
        world = compute_world_benchmark(returns)

    aligned = returns.join(world, how="inner")
    betas = {}
    X = sm.add_constant(aligned["World"])
    for country in returns.columns:
        y = aligned[country]
        model = sm.OLS(y, X, missing="drop").fit()
        betas[country] = model.params.get("World", np.nan)
    return pd.Series(betas, name="beta")
