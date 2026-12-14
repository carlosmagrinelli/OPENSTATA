import numpy as np
import pandas as pd
import pytest

from openstata import adf_test, difference, lag, rolling_stat


def test_lag_difference_and_rolling_preserve_index():
    values = pd.Series([1.0, 2.0, 4.0], index=["a", "b", "c"])
    assert lag(values).index.tolist() == ["a", "b", "c"]
    assert difference(values).iloc[-1] == 2.0
    assert rolling_stat(values, 2, "mean").iloc[-1] == 3.0


def test_adf_returns_structured_statistics():
    rng = np.random.default_rng(7)
    stationary = pd.Series(rng.normal(size=200))
    result = adf_test(stationary)
    assert {"statistic", "p_value", "used_lag", "n_observations"}.issubset(result.index)
    assert result["n_observations"] > 0


def test_timeseries_validates_parameters():
    with pytest.raises(ValueError):
        lag(pd.Series([1, 2]), 0)
    with pytest.raises(ValueError):
        rolling_stat(pd.Series([1, 2]), 2, "unknown")
    with pytest.raises(ValueError):
        adf_test(pd.Series([1, 2, 3]), maxlag=-1)
