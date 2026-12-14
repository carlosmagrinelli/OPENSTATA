from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass(frozen=True)
class OLSResult:
    """Stable, serializable view of a fitted OLS model."""

    coefficients: pd.DataFrame
    r_squared: float
    adjusted_r_squared: float
    n_observations: int
    degrees_of_freedom_resid: float
    covariance_type: str

    @property
    def params(self) -> pd.Series:
        """Estimated coefficients indexed by regressor name."""
        return self.coefficients["coefficient"]

    def summary(self) -> str:
        """Return a compact text summary suitable for logs and notebooks."""
        lines = [
            "OLS regression",
            f"Observations: {self.n_observations}",
            f"R-squared: {self.r_squared:.6f}",
            f"Adjusted R-squared: {self.adjusted_r_squared:.6f}",
            f"Covariance: {self.covariance_type}",
            "",
            self.coefficients.to_string(float_format=lambda value: f"{value:.6f}"),
        ]
        return "\n".join(lines)


def ols(
    y: pd.Series,
    X: pd.DataFrame,
    *,
    add_intercept: bool = True,
    cov_type: str = "HC1",
) -> OLSResult:
    """Fit an OLS model and return a stable result object.

    Parameters
    ----------
    y:
        Numeric dependent variable.
    X:
        Numeric regressor columns. Column names are preserved in the output.
    add_intercept:
        Add a constant column named ``const`` when true.
    cov_type:
        Statsmodels covariance estimator. ``HC1`` is the default robust choice;
        ``nonrobust`` is available when classical homoskedastic inference is
        explicitly desired.
    """
    if not isinstance(X, pd.DataFrame) or X.empty:
        raise ValueError("X must be a non-empty pandas DataFrame")
    if not X.columns.is_unique:
        raise ValueError("X must have unique column names")
    frame = pd.concat([pd.Series(y, name="__y__"), X], axis=1)
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
    if frame.empty:
        raise ValueError("y and X must contain at least one complete numeric observation")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("y and X must contain only finite numeric values")
    target = frame.pop("__y__")
    design = frame
    if add_intercept:
        design = sm.add_constant(design, has_constant="add")
    if design.shape[0] <= design.shape[1]:
        raise ValueError("OLS requires more complete observations than parameters")
    try:
        fitted = sm.OLS(target, design, missing="raise").fit(cov_type=cov_type)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"could not fit OLS model: {exc}") from exc
    table = pd.DataFrame({
        "coefficient": fitted.params,
        "std_error": fitted.bse,
        "t_statistic": fitted.tvalues,
        "p_value": fitted.pvalues,
        "ci_low": fitted.conf_int()[0],
        "ci_high": fitted.conf_int()[1],
    })
    return OLSResult(
        coefficients=table,
        r_squared=float(fitted.rsquared),
        adjusted_r_squared=float(fitted.rsquared_adj),
        n_observations=int(fitted.nobs),
        degrees_of_freedom_resid=float(fitted.df_resid),
        covariance_type=cov_type,
    )
