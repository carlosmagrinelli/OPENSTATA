from __future__ import annotations

import numpy as np
import pandas as pd


def _clean(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        raise ValueError("series must contain at least one numeric value")
    return values.astype(float)


def returns(prices: pd.Series, method: str = "simple") -> pd.Series:
    """Compute simple or logarithmic period returns from prices."""
    prices = _clean(prices)
    if (prices <= 0).any():
        raise ValueError("prices must be strictly positive")
    if method == "simple":
        return prices.pct_change().dropna()
    if method == "log":
        return np.log(prices).diff().dropna()
    raise ValueError("method must be 'simple' or 'log'")


def descriptive_stats(series: pd.Series) -> pd.Series:
    """Return count, mean, standard deviation, quantiles and extremes."""
    values = _clean(series)
    return pd.Series({
        "count": float(values.size),
        "mean": values.mean(),
        "std": values.std(ddof=1),
        "min": values.min(),
        "p05": values.quantile(0.05),
        "median": values.median(),
        "p95": values.quantile(0.95),
        "max": values.max(),
    })


def volatility(returns_series: pd.Series, periods_per_year: int = 252) -> float:
    """Annualize sample standard deviation of periodic returns."""
    values = _clean(returns_series)
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    return float(values.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe_ratio(returns_series: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    """Annualized excess-return Sharpe ratio using a constant annual risk-free rate."""
    values = _clean(returns_series)
    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive")
    periodic_rf = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    excess = values - periodic_rf
    std = excess.std(ddof=1)
    if std == 0:
        return float("nan")
    return float(excess.mean() / std * np.sqrt(periods_per_year))


def annualized_return(prices: pd.Series, periods_per_year: int = 252) -> float:
    """Annualize compounded return from a price series."""
    prices = _clean(prices)
    if len(prices) < 2 or periods_per_year <= 0:
        raise ValueError("at least two prices and a positive periods_per_year are required")
    years = (len(prices) - 1) / periods_per_year
    return float((prices.iloc[-1] / prices.iloc[0]) ** (1 / years) - 1)


def max_drawdown(prices: pd.Series) -> float:
    """Return the worst peak-to-trough percentage loss, as a negative number."""
    prices = _clean(prices)
    if (prices <= 0).any():
        raise ValueError("prices must be strictly positive")
    drawdowns = prices / prices.cummax() - 1
    return float(drawdowns.min())


def value_at_risk(returns_series: pd.Series, confidence: float = 0.95) -> float:
    """Historical one-period VaR as a positive loss threshold."""
    values = _clean(returns_series)
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    return float(-values.quantile(1 - confidence))


def correlation_matrix(data: pd.DataFrame) -> pd.DataFrame:
    """Return pairwise Pearson correlations for numeric asset columns."""
    numeric = data.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        raise ValueError("data must contain at least two numeric columns")
    return numeric.corr()
