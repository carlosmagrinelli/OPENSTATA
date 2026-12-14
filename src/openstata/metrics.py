from __future__ import annotations

import numpy as np
import pandas as pd


def _clean(series: pd.Series, *, name: str = "series") -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").dropna()
    if values.empty:
        raise ValueError(f"{name} must contain at least one numeric value")
    return values.astype(float)


def _periods_check(periods_per_year: int) -> None:
    if not isinstance(periods_per_year, int) or periods_per_year <= 0:
        raise ValueError("periods_per_year must be a positive integer")


def returns(prices: pd.Series, method: str = "simple") -> pd.Series:
    """Compute simple or logarithmic period returns from strictly positive prices."""
    prices = _clean(prices, name="prices")
    if (prices <= 0).any():
        raise ValueError("prices must be strictly positive")
    if method == "simple":
        return prices.pct_change().dropna()
    if method == "log":
        return np.log(prices).diff().dropna()
    raise ValueError("method must be 'simple' or 'log'")


def cumulative_returns(returns_series: pd.Series) -> pd.Series:
    """Build a wealth index starting at 1.0 from simple returns."""
    values = _clean(returns_series, name="returns_series")
    if (values <= -1).any():
        raise ValueError("simple returns must be greater than -1")
    return (1 + values).cumprod()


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
    """Annualize sample standard deviation of periodic simple returns."""
    _periods_check(periods_per_year)
    values = _clean(returns_series, name="returns_series")
    return float(values.std(ddof=1) * np.sqrt(periods_per_year))


def rolling_volatility(returns_series: pd.Series, window: int = 21, periods_per_year: int = 252) -> pd.Series:
    """Return annualized rolling sample volatility."""
    _periods_check(periods_per_year)
    if not isinstance(window, int) or window < 2:
        raise ValueError("window must be an integer greater than or equal to 2")
    values = _clean(returns_series, name="returns_series")
    return values.rolling(window).std(ddof=1) * np.sqrt(periods_per_year)


def sharpe_ratio(returns_series: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    """Annualized excess-return Sharpe ratio using a constant annual risk-free rate."""
    _periods_check(periods_per_year)
    values = _clean(returns_series, name="returns_series")
    if risk_free_rate <= -1:
        raise ValueError("risk_free_rate must be greater than -1")
    periodic_rf = (1 + risk_free_rate) ** (1 / periods_per_year) - 1
    excess = values - periodic_rf
    std = excess.std(ddof=1)
    if std == 0:
        return float("nan")
    return float(excess.mean() / std * np.sqrt(periods_per_year))


def sortino_ratio(returns_series: pd.Series, target_return: float = 0.0, periods_per_year: int = 252) -> float:
    """Annualized excess return divided by downside deviation."""
    _periods_check(periods_per_year)
    values = _clean(returns_series, name="returns_series")
    downside = (values - target_return).clip(upper=0)
    downside_deviation = np.sqrt((downside**2).mean())
    if downside_deviation == 0:
        return float("nan")
    return float((values.mean() - target_return) / downside_deviation * np.sqrt(periods_per_year))


def annualized_return(prices: pd.Series, periods_per_year: int = 252) -> float:
    """Annualize compounded return from a price series."""
    _periods_check(periods_per_year)
    prices = _clean(prices, name="prices")
    if (prices <= 0).any() or len(prices) < 2:
        raise ValueError("prices must be positive and contain at least two values")
    years = (len(prices) - 1) / periods_per_year
    return float((prices.iloc[-1] / prices.iloc[0]) ** (1 / years) - 1)


def max_drawdown(prices: pd.Series) -> float:
    """Return the worst peak-to-trough percentage loss, as a negative number."""
    prices = _clean(prices, name="prices")
    if (prices <= 0).any():
        raise ValueError("prices must be strictly positive")
    drawdowns = prices / prices.cummax() - 1
    return float(drawdowns.min())


def value_at_risk(returns_series: pd.Series, confidence: float = 0.95) -> float:
    """Historical one-period VaR as a positive loss threshold."""
    values = _clean(returns_series, name="returns_series")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    return float(-values.quantile(1 - confidence))


def correlation_matrix(data: pd.DataFrame) -> pd.DataFrame:
    """Return pairwise Pearson correlations for numeric asset columns."""
    numeric = data.select_dtypes(include="number")
    if numeric.shape[1] < 2:
        raise ValueError("data must contain at least two numeric columns")
    return numeric.corr()
