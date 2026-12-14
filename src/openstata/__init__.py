"""Openstata: transparent statistics and risk analytics for financial time series."""

from .metrics import (
    annualized_return,
    correlation_matrix,
    cumulative_returns,
    descriptive_stats,
    max_drawdown,
    returns,
    rolling_volatility,
    sharpe_ratio,
    sortino_ratio,
    value_at_risk,
    volatility,
)
from .portfolio import portfolio_returns, portfolio_statistics
from .regression import OLSResult, ols

__version__ = "0.3.0"
__all__ = [
    "annualized_return",
    "correlation_matrix",
    "cumulative_returns",
    "descriptive_stats",
    "max_drawdown",
    "OLSResult",
    "ols",
    "portfolio_returns",
    "portfolio_statistics",
    "returns",
    "rolling_volatility",
    "sharpe_ratio",
    "sortino_ratio",
    "value_at_risk",
    "volatility",
]
