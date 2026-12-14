from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


@dataclass(frozen=True)
class OLSResult:
    """Stable, inspectable view of a fitted linear model."""

    coefficients: pd.DataFrame
    covariance: pd.DataFrame
    fitted_values: pd.Series
    residuals: pd.Series
    exog: pd.DataFrame
    r_squared: float
    adjusted_r_squared: float
    n_observations: int
    degrees_of_freedom_resid: float
    covariance_type: str

    @property
    def params(self) -> pd.Series:
        return self.coefficients["coefficient"]

    def summary(self) -> str:
        lines = [
            "Linear regression",
            f"Observations: {self.n_observations}",
            f"R-squared: {self.r_squared:.6f}",
            f"Adjusted R-squared: {self.adjusted_r_squared:.6f}",
            f"Covariance: {self.covariance_type}",
            "",
            self.coefficients.to_string(float_format=lambda value: f"{value:.6f}"),
        ]
        return "\n".join(lines)


def _prepare(y: pd.Series, X: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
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
    return frame.pop("__y__"), frame


def _result(fitted) -> OLSResult:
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
        covariance=pd.DataFrame(fitted.cov_params(), index=fitted.params.index, columns=fitted.params.index),
        fitted_values=pd.Series(fitted.fittedvalues, index=fitted.model.data.row_labels),
        residuals=pd.Series(fitted.resid, index=fitted.model.data.row_labels),
        exog=pd.DataFrame(fitted.model.exog, index=fitted.model.data.row_labels, columns=fitted.model.exog_names),
        r_squared=float(fitted.rsquared),
        adjusted_r_squared=float(fitted.rsquared_adj),
        n_observations=int(fitted.nobs),
        degrees_of_freedom_resid=float(fitted.df_resid),
        covariance_type=str(getattr(fitted, "cov_type", "nonrobust")),
    )


def _fit_model(model, *, cov_type: str, cov_kwds: dict | None) -> OLSResult:
    try:
        fitted = model.fit(cov_type=cov_type, cov_kwds=cov_kwds or {})
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"could not fit regression model: {exc}") from exc
    return _result(fitted)


def ols(
    y: pd.Series,
    X: pd.DataFrame,
    *,
    add_intercept: bool = True,
    cov_type: str = "HC1",
    cov_kwds: dict | None = None,
) -> OLSResult:
    """Fit OLS; use ``cov_type='HAC'`` and ``cov_kwds={'maxlags': n}`` for Newey-West."""
    target, design = _prepare(y, X)
    if add_intercept:
        design = sm.add_constant(design, has_constant="add")
    if design.shape[0] <= design.shape[1]:
        raise ValueError("OLS requires more complete observations than parameters")
    return _fit_model(sm.OLS(target, design, missing="raise"), cov_type=cov_type, cov_kwds=cov_kwds)


def wls(
    y: pd.Series,
    X: pd.DataFrame,
    weights: pd.Series,
    *,
    add_intercept: bool = True,
    cov_type: str = "HC1",
    cov_kwds: dict | None = None,
) -> OLSResult:
    """Fit weighted least squares with strictly positive observation weights."""
    target, design = _prepare(y, X)
    weights = pd.to_numeric(pd.Series(weights), errors="coerce").reindex(target.index)
    if weights.isna().any() or (weights <= 0).any():
        raise ValueError("weights must be positive numeric values aligned to y")
    if add_intercept:
        design = sm.add_constant(design, has_constant="add")
    if design.shape[0] <= design.shape[1]:
        raise ValueError("WLS requires more complete observations than parameters")
    return _fit_model(sm.WLS(target, design, weights=weights, missing="raise"), cov_type=cov_type, cov_kwds=cov_kwds)


def gls(
    y: pd.Series,
    X: pd.DataFrame,
    *,
    sigma: np.ndarray | pd.DataFrame | None = None,
    add_intercept: bool = True,
    cov_type: str = "nonrobust",
    cov_kwds: dict | None = None,
) -> OLSResult:
    """Fit generalized least squares with an optional known covariance matrix."""
    target, design = _prepare(y, X)
    if add_intercept:
        design = sm.add_constant(design, has_constant="add")
    if design.shape[0] <= design.shape[1]:
        raise ValueError("GLS requires more complete observations than parameters")
    if sigma is not None and np.asarray(sigma).shape != (len(target), len(target)):
        raise ValueError("sigma must be a square covariance matrix matching observations")
    return _fit_model(sm.GLS(target, design, sigma=sigma, missing="raise"), cov_type=cov_type, cov_kwds=cov_kwds)


def t_test(result: OLSResult, parameter: str, null: float = 0.0) -> pd.Series:
    """Test one coefficient against a scalar null hypothesis."""
    if parameter not in result.params.index:
        raise KeyError(parameter)
    estimate = float(result.params[parameter])
    se = float(result.coefficients.loc[parameter, "std_error"])
    statistic = (estimate - null) / se
    p_value = 2 * stats.t.sf(abs(statistic), result.degrees_of_freedom_resid)
    return pd.Series({"estimate": estimate, "null": null, "statistic": statistic, "p_value": p_value})


def wald_test(result: OLSResult, restrictions: pd.DataFrame, null: pd.Series | None = None) -> pd.Series:
    """Run a Wald chi-square test for linear restrictions R beta = q."""
    R = restrictions.reindex(columns=result.params.index).fillna(0.0).to_numpy(dtype=float)
    q = np.zeros(R.shape[0]) if null is None else np.asarray(null, dtype=float)
    if q.shape != (R.shape[0],):
        raise ValueError("null must contain one value per restriction")
    delta = R @ result.params.to_numpy() - q
    middle = R @ result.covariance.to_numpy() @ R.T
    statistic = float(delta.T @ np.linalg.pinv(middle) @ delta)
    return pd.Series({"statistic": statistic, "df": float(R.shape[0]), "p_value": stats.chi2.sf(statistic, R.shape[0])})


def f_test(result: OLSResult, restrictions: pd.DataFrame, null: pd.Series | None = None) -> pd.Series:
    """Run a Wald F test for linear restrictions R beta = q."""
    test = wald_test(result, restrictions, null)
    return pd.Series({"statistic": test["statistic"] / test["df"], "df_num": test["df"], "df_denom": result.degrees_of_freedom_resid, "p_value": stats.f.sf(test["statistic"] / test["df"], test["df"], result.degrees_of_freedom_resid)})
