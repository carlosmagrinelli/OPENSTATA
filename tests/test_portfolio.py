import numpy as np
import pandas as pd
import pytest

from openstata import portfolio_returns, portfolio_statistics, rolling_volatility, sortino_ratio


def test_portfolio_returns_align_weights_by_name():
    assets = pd.DataFrame({"B": [0.02, 0.0], "A": [0.01, -0.01]})
    result = portfolio_returns(assets, {"A": 0.25, "B": 0.75})
    pd.testing.assert_series_equal(result, pd.Series([0.0175, -0.0025]), check_names=False)


def test_portfolio_statistics_has_auditable_fields():
    assets = pd.DataFrame({"A": [0.01, 0.02, -0.01, 0.0], "B": [0.0, 0.01, -0.02, 0.01]})
    summary = portfolio_statistics(assets, {"A": 0.6, "B": 0.4}, periods_per_year=4)
    assert set(summary.index) == {"periods", "total_return", "annualized_volatility", "sharpe_ratio", "max_drawdown"}
    assert summary["periods"] == 4


def test_rolling_and_sortino_metrics():
    values = pd.Series([0.01, -0.02, 0.015, -0.005])
    rolling = rolling_volatility(values, window=2, periods_per_year=4)
    assert rolling.iloc[0] != rolling.iloc[0]
    assert np.isfinite(rolling.iloc[-1])
    assert np.isfinite(sortino_ratio(values, periods_per_year=4))


def test_weights_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        portfolio_returns(pd.DataFrame({"A": [0.1], "B": [0.2]}), {"A": 0.5, "B": 0.25})
