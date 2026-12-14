from __future__ import annotations

import pandas as pd

from .regression import OLSResult, ols


def fixed_effects(
    y: pd.Series,
    X: pd.DataFrame,
    entity: pd.Series,
    *,
    cov_type: str = "HC1",
    cov_kwds: dict | None = None,
) -> OLSResult:
    """Estimate a one-way entity fixed-effects model by within transformation.

    The estimator removes each entity's time-invariant mean from `y` and `X`.
    The returned coefficients are slope effects; no intercept is estimated.
    """
    frame = pd.concat([pd.Series(y, name="__y__"), X, pd.Series(entity, name="__entity__")], axis=1).dropna()
    if frame.empty or frame["__entity__"].nunique() < 2:
        raise ValueError("panel data must contain at least two entities and complete observations")
    regressors = X.columns.tolist()
    demeaned = frame.groupby("__entity__", sort=False)[["__y__", *regressors]].transform(lambda value: value - value.mean())
    return ols(demeaned["__y__"], demeaned[regressors], add_intercept=False, cov_type=cov_type, cov_kwds=cov_kwds)
