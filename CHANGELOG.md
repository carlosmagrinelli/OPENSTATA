# Changelog

## 0.4.0 — Econometric workflow expansion

- Added WLS, GLS and HAC/Newey-West covariance support.
- Added t, F and Wald tests plus heteroskedasticity, autocorrelation and VIF diagnostics.
- Added entity fixed-effects estimation, time-series lags, differences, rolling statistics and ADF testing.
- Added a two-by-two Difference-in-Differences estimator.
- Added CSV, Markdown and HTML table export plus deterministic Markdown reports.
- Added `metrics`, `regress` and `did` CLI subcommands while preserving the legacy metrics invocation.

## 0.3.0 — Econometrics foundation

- Added OLS estimation through a stable `OLSResult` object.
- Added HC1 robust covariance as the default inference option.
- Added coefficient tables with standard errors, t statistics, p values and confidence intervals.
- Added observations, residual degrees of freedom and R-squared metadata.
- Added input validation for incomplete, non-numeric and underdetermined designs.
- Expanded project documentation to define scope, limitations and the path toward a professional open econometrics platform.

## 0.2.0 — Portfolio analytics

- Added portfolio returns and portfolio statistics.
- Added rolling volatility and Sortino ratio.
- Improved CLI input validation and documentation.
