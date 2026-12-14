from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


@dataclass(frozen=True)
class ARIMAResult:
    """Stable view of a fitted ARIMA model."""

    params: pd.Series
    fitted_values: pd.Series
    residuals: pd.Series
    aic: float
    bic: float
    order: tuple[int, int, int]
    seasonal_order: tuple[int, int, int, int]
    _model: object

    def forecast(self, steps: int = 1) -> pd.Series:
        """Forecast a fixed number of future observations."""
        if not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer")
        return pd.Series(self._model.forecast(steps=steps))


def fit_arima(
    series: pd.Series,
    order: tuple[int, int, int] = (1, 0, 0),
    seasonal_order: tuple[int, int, int, int] = (0, 0, 0, 0),
) -> ARIMAResult:
    """Fit an ARIMA/SARIMA model using statsmodels' maximum likelihood estimator."""
    values = pd.to_numeric(pd.Series(series), errors="coerce").dropna()
    if len(values) < 8:
        raise ValueError("ARIMA requires at least eight numeric observations")
    if len(order) != 3 or len(seasonal_order) != 4 or any(int(value) < 0 for value in (*order, *seasonal_order)):
        raise ValueError("order and seasonal_order must contain non-negative integer tuples")
    try:
        fitted = ARIMA(values, order=order, seasonal_order=seasonal_order).fit()
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"could not fit ARIMA model: {exc}") from exc
    return ARIMAResult(
        params=pd.Series(fitted.params),
        fitted_values=pd.Series(fitted.fittedvalues, index=values.index),
        residuals=pd.Series(fitted.resid, index=values.index),
        aic=float(fitted.aic),
        bic=float(fitted.bic),
        order=order,
        seasonal_order=seasonal_order,
        _model=fitted,
    )
