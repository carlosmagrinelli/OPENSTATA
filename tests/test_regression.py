import numpy as np
import pandas as pd
import pytest

from openstata import OLSResult, ols


def test_ols_returns_named_coefficients_and_robust_inference():
    x = pd.Series([1, 2, 3, 4, 5], name="market")
    y = pd.Series([3, 5, 7, 9, 11], name="asset")
    result = ols(y, pd.DataFrame({"market": x}), cov_type="HC1")
    assert isinstance(result, OLSResult)
    assert result.params["const"] == pytest.approx(1.0)
    assert result.params["market"] == pytest.approx(2.0)
    assert result.n_observations == 5
    assert set(result.coefficients.columns) == {"coefficient", "std_error", "t_statistic", "p_value", "ci_low", "ci_high"}
    assert "Covariance: HC1" in result.summary()


def test_ols_drops_aligned_missing_rows_and_supports_no_intercept():
    y = pd.Series([1.0, 2.0, np.nan, 4.0])
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    result = ols(y, X, add_intercept=False)
    assert result.n_observations == 3
    assert list(result.params.index) == ["x"]


def test_ols_rejects_underdetermined_design():
    with pytest.raises(ValueError, match="more complete observations"):
        ols(pd.Series([1.0, 2.0]), pd.DataFrame({"x": [1.0, 2.0]}))
