"""Simple, transparent statistics for financial time series."""

from .metrics import (
    annualized_return,
    correlation_matrix,
    descriptive_stats,
    max_drawdown,
    returns,
    sharpe_ratio,
    value_at_risk,
    volatility,
)

__version__ = "0.1.0"
__all__ = [
    "annualized_return",
    "correlation_matrix",
    "descriptive_stats",
    "max_drawdown",
    "returns",
    "sharpe_ratio",
    "value_at_risk",
    "volatility",
]
