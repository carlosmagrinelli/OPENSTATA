from __future__ import annotations

import pandas as pd

from .regression import OLSResult, ols


def difference_in_differences(
    y: pd.Series,
    treated: pd.Series,
    post: pd.Series,
    *,
    covariates: pd.DataFrame | None = None,
    cov_type: str = "HC1",
    cov_kwds: dict | None = None,
) -> OLSResult:
    """Estimate a two-group, two-period DiD model.

    The coefficient on `treated_post` is the DiD estimate. Identification
    requires a credible parallel-trends assumption and treatment timing.
    """
    frame = pd.DataFrame({"treated": treated, "post": post, "y": y}).apply(pd.to_numeric, errors="coerce")
    if not ((frame["treated"].dropna().isin([0, 1])).all() and (frame["post"].dropna().isin([0, 1])).all()):
        raise ValueError("treated and post must be binary 0/1 indicators")
    frame["treated_post"] = frame["treated"] * frame["post"]
    X = frame[["treated", "post", "treated_post"]]
    if covariates is not None:
        X = pd.concat([X, covariates], axis=1)
    return ols(frame["y"], X, cov_type=cov_type, cov_kwds=cov_kwds)
