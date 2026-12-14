import numpy as np
import pandas as pd
import pytest

from openstata import f_test, gls, ols, t_test, wald_test, wls


def sample():
    x = pd.DataFrame({"x": [1.0, 2, 3, 4, 5, 6]})
    y = pd.Series([2.1, 3.9, 6.2, 7.8, 10.1, 12.2])
    return y, x


def test_wls_gls_and_hac_fit():
    y, x = sample()
    assert wls(y, x, pd.Series([1, 2, 1, 2, 1, 2])).params["x"] == pytest.approx(2.0, abs=0.2)
    assert gls(y, x).n_observations == 6
    assert ols(y, x, cov_type="HAC", cov_kwds={"maxlags": 1}).covariance_type == "HAC"


def test_inference_tests_return_p_values():
    y, x = sample()
    result = ols(y, x)
    single = t_test(result, "x")
    restriction = pd.DataFrame([[0, 1]], columns=["const", "x"])
    assert single["p_value"] >= 0
    assert wald_test(result, restriction)["p_value"] >= 0
    assert f_test(result, restriction)["p_value"] >= 0


def test_invalid_weights_and_sigma_fail():
    y, x = sample()
    with pytest.raises(ValueError):
        wls(y, x, pd.Series([1, 0, 1, 1, 1, 1]))
    with pytest.raises(ValueError):
        gls(y, x, sigma=np.eye(2))
