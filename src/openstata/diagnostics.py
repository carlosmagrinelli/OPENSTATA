from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_breuschpagan, het_white
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .regression import OLSResult


def heteroskedasticity_tests(result: OLSResult, X: pd.DataFrame) -> pd.DataFrame:
    """Return Breusch-Pagan and White test statistics for a fitted model."""
    design = sm.add_constant(X, has_constant="add")
    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(result.residuals, design)
    white_lm, white_lm_p, white_f, white_f_p = het_white(result.residuals, design)
    return pd.DataFrame({
        "test": ["breusch_pagan_lm", "breusch_pagan_f", "white_lm", "white_f"],
        "statistic": [bp_lm, bp_f, white_lm, white_f],
        "p_value": [bp_lm_p, bp_f_p, white_lm_p, white_f_p],
    }).set_index("test")


def autocorrelation_test(result: OLSResult, nlags: int = 1) -> pd.Series:
    """Run the Breusch-Godfrey LM test for residual autocorrelation."""
    if nlags < 1:
        raise ValueError("nlags must be at least 1")
    lm, lm_p, f_value, f_p = acorr_breusch_godfrey(result_to_statsmodels(result), nlags=nlags, store=False)
    return pd.Series({"lm_statistic": lm, "lm_p_value": lm_p, "f_statistic": f_value, "f_p_value": f_p})


def result_to_statsmodels(result: OLSResult):
    """Create the minimal results adapter required by statsmodels diagnostics."""
    class Adapter:
        resid = result.residuals
        model = type("Model", (), {"exog": result.exog.to_numpy(), "k_constant": int("const" in result.exog.columns)})()
        k_constant = int("const" in result.exog.columns)
        nobs = result.n_observations
        df_resid = result.degrees_of_freedom_resid
    return Adapter()


def variance_inflation(X: pd.DataFrame) -> pd.Series:
    """Return VIF by regressor; constant columns are included for transparency."""
    numeric = X.apply(pd.to_numeric, errors="coerce").dropna()
    if numeric.shape[1] < 2:
        raise ValueError("X must contain at least two numeric regressors")
    design = sm.add_constant(numeric, has_constant="add")
    return pd.Series(
        [variance_inflation_factor(design.to_numpy(dtype=float), i) for i in range(design.shape[1])],
        index=design.columns,
        name="VIF",
    )
