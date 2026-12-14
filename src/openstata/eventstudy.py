from __future__ import annotations

import pandas as pd

from .regression import OLSResult, ols


def event_study(
    y: pd.Series,
    entity: pd.Series,
    time: pd.Series,
    treatment_time: pd.Series,
    *,
    leads: int = 4,
    lags: int = 4,
    reference_period: int = -1,
    cov_type: str = "HC1",
    cov_kwds: dict | None = None,
) -> OLSResult:
    """Estimate event-time indicators with unit and calendar-time fixed effects.

    Untreated observations receive zero for all event indicators. The result is
    descriptive unless treatment timing and parallel-trend assumptions are
    justified; staggered adoption and heterogeneous effects need extra care.
    """
    if leads < 0 or lags < 0 or not leads + lags:
        raise ValueError("leads and lags must be non-negative and not both zero")
    frame = pd.DataFrame({"y": y, "entity": entity, "time": time, "treatment_time": treatment_time}).dropna(subset=["y", "entity", "time"])
    frame["relative_time"] = frame["time"] - frame["treatment_time"]
    periods = [period for period in range(-leads, lags + 1) if period != reference_period]
    if reference_period < -leads or reference_period > lags:
        raise ValueError("reference_period must lie inside the event window")
    X = pd.DataFrame(index=frame.index)
    for period in periods:
        X[f"event_{period:+d}"] = ((frame["relative_time"] == period) & frame["treatment_time"].notna()).astype(float)
    entity_dummies = pd.get_dummies(frame["entity"], prefix="entity", drop_first=True, dtype=float)
    time_dummies = pd.get_dummies(frame["time"], prefix="time", drop_first=True, dtype=float)
    X = pd.concat([X, entity_dummies, time_dummies], axis=1)
    kwargs = dict(cov_kwds or {})
    if cov_type.lower() == "cluster" and "groups" not in kwargs:
        kwargs["groups"] = frame["entity"]
    return ols(frame["y"], X, add_intercept=False, cov_type=cov_type, cov_kwds=kwargs)
