from __future__ import annotations

import inspect
from typing import Literal

import pandas as pd
from statsmodels.tsa.stattools import adfuller


def lag(series: pd.Series, periods: int = 1) -> pd.Series:
    """Return a lagged series with the original index and leading NaNs."""
    if not isinstance(periods, int) or periods < 1:
        raise ValueError("periods must be a positive integer")
    return pd.Series(series).shift(periods)


def difference(series: pd.Series, periods: int = 1) -> pd.Series:
    """Return a first difference while preserving the index."""
    if not isinstance(periods, int) or periods < 1:
        raise ValueError("periods must be a positive integer")
    return pd.Series(series).diff(periods)


def rolling_stat(
    series: pd.Series,
    window: int,
    statistic: Literal["mean", "std", "sum", "min", "max", "median"],
    *,
    min_periods: int | None = None,
    center: bool = False,
) -> pd.Series:
    """Compute a named rolling statistic without using future observations by default."""
    if not isinstance(window, int) or window < 1:
        raise ValueError("window must be a positive integer")
    if min_periods is not None and not 1 <= min_periods <= window:
        raise ValueError("min_periods must be between 1 and window")
    if statistic not in {"mean", "std", "sum", "min", "max", "median"}:
        raise ValueError("statistic must be mean, std, sum, min, max or median")
    values = pd.to_numeric(pd.Series(series), errors="coerce")
    rolling = values.rolling(window, min_periods=min_periods, center=center)
    return getattr(rolling, statistic)()


def rolling_summary(series: pd.Series, window: int = 21) -> pd.DataFrame:
    """Return rolling mean, standard deviation and minimum/maximum."""
    if not isinstance(window, int) or window < 2:
        raise ValueError("window must be at least 2")
    values = pd.to_numeric(pd.Series(series), errors="coerce")
    rolling = values.rolling(window)
    return pd.DataFrame({"mean": rolling.mean(), "std": rolling.std(ddof=1), "min": rolling.min(), "max": rolling.max()})


def adf_test(series: pd.Series, *, maxlag: int | None = None, regression: str = "c") -> pd.Series:
    """Run the Augmented Dickey-Fuller unit-root test."""
    values = pd.to_numeric(pd.Series(series), errors="coerce").dropna()
    if len(values) < 5:
        raise ValueError("ADF requires at least five numeric observations")
    if maxlag is not None and maxlag < 0:
        raise ValueError("maxlag must be non-negative")
    kwargs = {"maxlag": maxlag, "regression": regression, "autolag": "AIC"}
    if "result_object" in inspect.signature(adfuller).parameters:
        kwargs["result_object"] = False
    statistic, p_value, used_lag, nobs, critical_values, information_criterion = adfuller(values, **kwargs)
    return pd.Series({"statistic": statistic, "p_value": p_value, "used_lag": used_lag, "n_observations": nobs, "critical_1pct": critical_values["1%"], "critical_5pct": critical_values["5%"], "critical_10pct": critical_values["10%"], "aic": information_criterion})
