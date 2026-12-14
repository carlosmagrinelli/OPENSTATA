from __future__ import annotations

import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import linear_reset
from statsmodels.stats.stattools import jarque_bera

from .regression import OLSResult


def specification_tests(result: OLSResult, *, power: int = 2) -> pd.Series:
    """Run Ramsey RESET and Jarque-Bera residual diagnostics."""
    if power < 2:
        raise ValueError("power must be at least 2")
    observed = result.fitted_values + result.residuals
    base = sm.OLS(observed, result.exog).fit()
    reset = linear_reset(base, power=power, use_f=True)
    jb_stat, jb_p, skewness, kurtosis = jarque_bera(result.residuals)
    return pd.Series({"reset_statistic": float(reset.fvalue), "reset_p_value": float(reset.pvalue), "jarque_bera": float(jb_stat), "jarque_bera_p_value": float(jb_p), "residual_skewness": float(skewness), "residual_kurtosis": float(kurtosis)})
