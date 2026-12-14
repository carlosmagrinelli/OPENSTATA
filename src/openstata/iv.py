from __future__ import annotations

import numpy as np
import pandas as pd
from linearmodels.iv import IV2SLS

from .regression import OLSResult


def iv_2sls(
    y: pd.Series,
    exog: pd.DataFrame,
    endogenous: pd.DataFrame,
    instruments: pd.DataFrame,
    *,
    add_intercept: bool = True,
    cov_type: str = "robust",
) -> OLSResult:
    """Estimate a linear IV model with two-stage least squares.

    `instruments` must contain excluded instruments for `endogenous`; exogenous
    regressors are automatically included as their own instruments by the
    estimator. The first-stage relevance and exclusion restrictions remain the
    analyst's responsibility.
    """
    if exog.empty or endogenous.empty or instruments.empty:
        raise ValueError("exog, endogenous and instruments must be non-empty")
    frame = pd.concat([pd.Series(y, name="__y__"), exog, endogenous, instruments], axis=1).dropna()
    if frame.empty:
        raise ValueError("IV inputs must contain complete observations")
    y_clean = frame.pop("__y__")
    exog_clean = frame[exog.columns].copy()
    endog_clean = frame[endogenous.columns].copy()
    instruments_clean = frame[instruments.columns].copy()
    if add_intercept and not any(exog_clean[column].nunique(dropna=False) <= 1 for column in exog_clean.columns):
        exog_clean.insert(0, "const", 1.0)
    if len(frame) <= exog_clean.shape[1] + endog_clean.shape[1]:
        raise ValueError("IV requires more observations than estimated parameters")
    try:
        fitted = IV2SLS(y_clean, exog_clean, endog_clean, instruments_clean).fit(cov_type=cov_type)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"could not fit IV model: {exc}") from exc
    ci = fitted.conf_int()
    table = pd.DataFrame({
        "coefficient": fitted.params,
        "std_error": fitted.std_errors,
        "t_statistic": fitted.tstats,
        "p_value": fitted.pvalues,
        "ci_low": ci.iloc[:, 0],
        "ci_high": ci.iloc[:, 1],
    })
    design = pd.concat([exog_clean, endog_clean], axis=1)
    return OLSResult(
        coefficients=table,
        covariance=pd.DataFrame(fitted.cov, index=table.index, columns=table.index),
        fitted_values=pd.Series(fitted.fitted_values.iloc[:, 0], index=frame.index),
        residuals=pd.Series(fitted.resids, index=frame.index),
        exog=design,
        r_squared=float(fitted.rsquared),
        adjusted_r_squared=float("nan"),
        n_observations=int(fitted.nobs),
        degrees_of_freedom_resid=float(fitted.df_resid),
        covariance_type=str(cov_type),
    )
