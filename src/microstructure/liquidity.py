"""Liquidity-related transformations and summaries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd


@dataclass
class LiquidityConfig:
    trading_start: str = "08:15"
    trading_end: str = "16:25"
    spread_quantiles: Tuple[float, float] = (0.01, 0.99)
    depth_quantiles: Tuple[float, float] = (0.01, 0.99)


def compute_liquidity_measures(
    lob: pd.DataFrame,
    *,
    stocks: Iterable[str] | None = None,
    random_state: int | None = 1234,
    config: LiquidityConfig | None = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Clean the limit order book and add liquidity diagnostics."""

    cfg = config or LiquidityConfig()
    lob = lob.copy()

    available_stocks = sorted(lob["Stock"].unique())
    if stocks is None:
        rng = np.random.default_rng(random_state)
        stocks = sorted(rng.choice(available_stocks[3:-3], size=3, replace=False))
    else:
        missing = sorted(set(stocks) - set(available_stocks))
        if missing:
            raise ValueError(f"Requested stocks not found: {missing}")
        stocks = list(stocks)

    lob = lob[lob["Stock"].isin(stocks)].copy()
    lob.sort_values(["Stock", "timestamp"], inplace=True)
    lob.reset_index(drop=True, inplace=True)
    lob = lob.groupby("Stock").apply(lambda df: df.ffill().bfill()).reset_index(drop=True)

    lob["midquote"] = (lob["Bid"] + lob["Ask"]) / 2
    lob["midquote_return"] = (
        lob.groupby("Stock")["midquote"].pct_change(fill_method=None)
    )
    lob["spread_bps"] = ((lob["Ask"] - lob["Bid"]) / lob["midquote"]) * 10_000
    lob["depth"] = 0.5 * (
        (lob["Bid size"] * lob["Bid"]) + (lob["Ask size"] * lob["Ask"])
    )

    lob["time"] = lob["timestamp"].dt.time
    start = pd.to_datetime(cfg.trading_start).time()
    end = pd.to_datetime(cfg.trading_end).time()
    lob = lob[(lob["time"] >= start) & (lob["time"] <= end)]

    if "spread_bps" in lob:
        lob = lob[lob["spread_bps"] >= 0]

    if {"Last", "Volume", "Num. Trades"} <= set(lob.columns):
        mask = lob["Last"].isna() & lob["Volume"].isna() & lob["Num. Trades"].isna()
        lob = lob[~mask]

    for metric, (q_low, q_high) in {
        "spread_bps": cfg.spread_quantiles,
        "depth": cfg.depth_quantiles,
    }.items():
        if metric in lob:
            for stock in stocks:
                series = lob.loc[lob["Stock"] == stock, metric]
                lower, upper = series.quantile([q_low, q_high])
                clip_mask = (series < lower) | (series > upper)
                lob.loc[clip_mask & (lob["Stock"] == stock), metric] = np.nan

    lob.dropna(
        subset=["midquote", "spread_bps", "depth"], how="all", inplace=True
    )

    return lob, stocks


def summarize_liquidity_statistics(
    lob: pd.DataFrame,
    metric: str,
    stocks: Iterable[str],
) -> pd.DataFrame:
    """Return descriptive statistics for a given liquidity metric."""

    results = []
    for stock in stocks:
        series = lob.loc[lob["Stock"] == stock, metric].dropna()
        if series.empty:
            continue
        results.append(
            {
                "Stock": stock,
                "mean": series.mean(),
                "median": series.median(),
                "std": series.std(),
                "min": series.min(),
                "max": series.max(),
                "p01": series.quantile(0.01),
                "p99": series.quantile(0.99),
            }
        )
    return pd.DataFrame(results)


def summarize_intraday_liquidity(
    lob: pd.DataFrame,
    metrics: Iterable[str] = ("spread_bps", "depth"),
) -> pd.DataFrame:
    """Average liquidity metrics by trading hour for each stock."""

    data = lob.copy()
    data["hour"] = data["timestamp"].dt.hour
    grouped = (
        data.groupby(["Stock", "hour"])[list(metrics)]
        .mean()
        .reset_index()
        .sort_values(["Stock", "hour"])
    )
    return grouped


def daily_liquidity_panel(
    lob: pd.DataFrame,
    stock: str,
) -> pd.DataFrame:
    """Construct a daily panel with average spread, depth, and volatility."""

    panel = (
        lob[lob["Stock"] == stock]
        .assign(date=lambda df: df["timestamp"].dt.date)
        .groupby("date")
        .agg(
            avg_spread=("spread_bps", "mean"),
            avg_depth=("depth", "mean"),
            vol_midquote=("midquote_return", lambda x: np.nanmean(np.abs(x))),
        )
        .dropna()
    )
    panel.index = pd.to_datetime(panel.index)
    return panel
