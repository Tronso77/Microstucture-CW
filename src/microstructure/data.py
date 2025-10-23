"""Data access helpers for the Microstructure project."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import pandas as pd


def _candidate_paths(path: Path) -> Iterable[Path]:
    yield path
    if path.is_absolute():
        return

    cwd_path = Path.cwd() / path
    if cwd_path != path:
        yield cwd_path

    project_root = Path(__file__).resolve().parents[2]
    root_path = project_root / path
    if root_path != cwd_path:
        yield root_path

    assets_path = project_root / "assets" / path
    if assets_path not in {path, cwd_path, root_path}:
        yield assets_path


def _resolve_path(filepath: str | Path) -> Path:
    original = Path(filepath)
    for candidate in _candidate_paths(original):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"File not found: {original}")


def load_limit_order_book(
    filepath: str | Path = "SMM921_trading_data_2025 2.csv",
    *,
    parse_dates: str = "Date and time",
) -> pd.DataFrame:
    """Load the high-frequency limit order book data."""

    path = _resolve_path(filepath)
    df = pd.read_csv(path, parse_dates=[parse_dates])
    df.rename(columns={parse_dates: "timestamp"}, inplace=True)
    return df


def load_portfolio_returns(
    filepath: str | Path = "SMM921_pf_data_2025.xlsx",
    *,
    index_col: str = "Date",
) -> Tuple[pd.DataFrame, pd.Series]:
    """Return monthly portfolio levels and percentage returns."""

    path = _resolve_path(filepath)
    prices = pd.read_excel(path, index_col=index_col)
    prices.index = pd.to_datetime(prices.index)
    returns = prices.pct_change().dropna(how="all")
    world = returns.mean(axis=1).rename("World")
    return returns, world
