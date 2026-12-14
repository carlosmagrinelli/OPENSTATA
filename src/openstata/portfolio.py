from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import max_drawdown, sharpe_ratio, volatility


def _validated_weights(weights: pd.Series | dict[str, float], columns: pd.Index) -> pd.Series:
    weights = pd.Series(weights, dtype=float)
    if weights.empty:
        raise ValueError("weights cannot be empty")
    if weights.isna().any() or not np.isfinite(weights).all():
        raise ValueError("weights must be finite numbers")
    if not weights.index.is_unique:
        raise ValueError("weights must have unique asset names")
    missing = weights.index.difference(columns)
    if len(missing):
        raise ValueError(f"weights contain assets missing from returns: {list(missing)}")
    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("weights must sum to 1.0")
    return weights.reindex(columns, fill_value=0.0)


def portfolio_returns(asset_returns: pd.DataFrame, weights: pd.Series | dict[str, float]) -> pd.Series:
    """Compute period-by-period portfolio returns for static asset weights."""
    numeric = asset_returns.select_dtypes(include="number").dropna(how="all")
    if numeric.empty:
        raise ValueError("asset_returns must contain numeric data")
    aligned_weights = _validated_weights(weights, numeric.columns)
    return numeric.mul(aligned_weights, axis="columns").sum(axis="columns", min_count=1).dropna()


def portfolio_statistics(
    asset_returns: pd.DataFrame,
    weights: pd.Series | dict[str, float],
    *,
    risk_free_rate: float = 0.0,
    periods_per_year: int = 252,
) -> pd.Series:
    """Return a compact risk/return summary for a static-weight portfolio."""
    series = portfolio_returns(asset_returns, weights)
    wealth = (1 + series).cumprod()
    return pd.Series({
        "periods": float(series.size),
        "total_return": float(wealth.iloc[-1] - 1),
        "annualized_volatility": volatility(series, periods_per_year),
        "sharpe_ratio": sharpe_ratio(series, risk_free_rate, periods_per_year),
        "max_drawdown": max_drawdown(wealth),
    })
