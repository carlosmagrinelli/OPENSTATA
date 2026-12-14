import numpy as np
import pandas as pd
import pytest

from openstata import (
    event_study,
    fit_arima,
    iv_2sls,
    ols,
    plot_drawdown,
    plot_residuals,
    plot_returns,
    specification_tests,
)


def test_iv_recovers_instrumented_effect():
    rng = np.random.default_rng(5)
    z = pd.Series(np.arange(1, 31), name="z")
    x = 0.8 * z + pd.Series(rng.normal(size=30), name="x")
    y = 1.5 * x + pd.Series(rng.normal(size=30), name="y")
    result = iv_2sls(y, pd.DataFrame({"constant": 1.0}, index=z.index), pd.DataFrame({"x": x}), pd.DataFrame({"z": z}))
    assert result.params["x"] == pytest.approx(1.5, abs=0.25)


def test_arima_forecasts_and_event_study_exposes_event_terms():
    series = pd.Series(np.cumsum(np.random.default_rng(4).normal(size=30)))
    result = fit_arima(series, order=(1, 0, 0))
    assert len(result.forecast(3)) == 3
    entity = pd.Series(np.repeat(["a", "b", "c", "d", "e", "f"], 8))
    time = pd.Series(list(range(8)) * 6)
    treatment_time = pd.Series(np.repeat([3, 3, 3, np.nan, np.nan, np.nan], 8))
    outcome = pd.Series(np.arange(48, dtype=float))
    study = event_study(outcome, entity, time, treatment_time, leads=1, lags=1)
    assert any(name.startswith("event_") for name in study.params.index)


def test_specification_and_plots(tmp_path):
    result = ols(pd.Series([1, 2, 3, 4, 5, 6]), pd.DataFrame({"x": [1, 2, 3, 4, 5, 6]}))
    assert "reset_p_value" in specification_tests(result)
    for output in [
        plot_returns(pd.Series([0.01, -0.02, 0.03]), tmp_path / "returns.png"),
        plot_drawdown(pd.Series([100, 95, 110]), tmp_path / "drawdown.png"),
        plot_residuals(result, tmp_path / "residuals.png"),
    ]:
        assert output.exists() and output.stat().st_size > 0
