import numpy as np
import pandas as pd
import pytest

from openstata import correlation_matrix, max_drawdown, returns, sharpe_ratio, value_at_risk, volatility


def test_simple_and_log_returns():
    prices = pd.Series([100, 110, 99])
    pd.testing.assert_series_equal(returns(prices), pd.Series([0.1, -0.1], index=[1, 2]), check_names=False)
    np.testing.assert_allclose(returns(prices, "log").to_numpy(), np.log([1.1, 0.9]))


def test_risk_metrics_are_reasonable():
    values = pd.Series([0.01, -0.02, 0.015, -0.005])
    assert volatility(values, periods_per_year=4) > 0
    assert value_at_risk(values, confidence=0.95) == pytest.approx(0.01775)
    assert np.isfinite(sharpe_ratio(values, periods_per_year=4))


def test_drawdown_and_correlation():
    assert max_drawdown(pd.Series([100, 120, 90, 110])) == pytest.approx(-0.25)
    matrix = correlation_matrix(pd.DataFrame({"a": [1, 2, 3], "b": [2, 4, 6]}))
    assert matrix.loc["a", "b"] == pytest.approx(1.0)


def test_invalid_inputs_fail_loudly():
    with pytest.raises(ValueError):
        returns(pd.Series([100, 0]))
    with pytest.raises(ValueError):
        value_at_risk(pd.Series([1, 2]), confidence=1.0)
