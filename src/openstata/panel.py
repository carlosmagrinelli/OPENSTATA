from __future__ import annotations

import pandas as pd

from .regression import OLSResult, ols


def fixed_effects(
    y: pd.Series,
    X: pd.DataFrame,
    entity: pd.Series,
    *,
    time: pd.Series | None = None,
    cov_type: str = "HC1",
    cov_kwds: dict | None = None,
) -> OLSResult:
    """Estimate one-way or two-way fixed effects using within transformation.

    If ``time`` is supplied, entity and time means are removed. For dependent
    observations within entities, pass ``cov_type='cluster'`` and
    ``cov_kwds={'groups': entity}`` to obtain entity-clustered covariance.
    """
    columns = list(X.columns)
    frame = pd.concat([pd.Series(y, name="__y__"), X, pd.Series(entity, name="__entity__")], axis=1)
    if time is not None:
        frame["__time__"] = pd.Series(time)
    frame = frame.dropna()
    if frame.empty or frame["__entity__"].nunique() < 2:
        raise ValueError("panel data must contain at least two entities and complete observations")
    if time is not None and frame["__time__"].nunique() < 2:
        raise ValueError("time fixed effects require at least two periods")
    values = ["__y__", *columns]
    if time is None:
        demeaned = frame[values] - frame.groupby("__entity__", sort=False)[values].transform("mean")
    else:
        grand = frame[values].mean()
        demeaned = (
            frame[values]
            - frame.groupby("__entity__", sort=False)[values].transform("mean")
            - frame.groupby("__time__", sort=False)[values].transform("mean")
            + grand
        )
    kwargs = dict(cov_kwds or {})
    if cov_type.lower() == "cluster" and "groups" not in kwargs:
        kwargs["groups"] = frame["__entity__"]
    return ols(demeaned["__y__"], demeaned[columns], add_intercept=False, cov_type=cov_type, cov_kwds=kwargs)
