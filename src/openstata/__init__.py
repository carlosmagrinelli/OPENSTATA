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
from .did import difference_in_differences
from .diagnostics import autocorrelation_test, heteroskedasticity_tests, variance_inflation
from .panel import fixed_effects
from .portfolio import portfolio_returns, portfolio_statistics
from .regression import OLSResult, f_test, gls, ols, t_test, wald_test, wls
from .reporting import export_table, render_report
from .timeseries import adf_test, difference, lag, rolling_stat, rolling_summary

__version__ = "0.4.0"
__all__ = [
    "annualized_return",
    "adf_test",
    "autocorrelation_test",
    "correlation_matrix",
    "cumulative_returns",
    "descriptive_stats",
    "difference_in_differences",
    "difference",
    "export_table",
    "f_test",
    "fixed_effects",
    "gls",
    "heteroskedasticity_tests",
    "lag",
    "max_drawdown",
    "OLSResult",
    "ols",
    "portfolio_returns",
    "portfolio_statistics",
    "render_report",
    "returns",
    "rolling_summary",
    "rolling_stat",
    "rolling_volatility",
    "sharpe_ratio",
    "sortino_ratio",
    "t_test",
    "value_at_risk",
    "volatility",
    "variance_inflation",
    "wald_test",
    "wls",
]
