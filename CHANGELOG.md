# Changelog

## Maintenance note

The repository's CI currently validates Python 3.9 and 3.12 on Ubuntu 24.04. The ADF implementation supports both older and newer compatible statsmodels APIs.

## 0.5.0 — Professional workflow modules

- Added entity and time fixed effects with optional entity clustering.
- Added two-stage least squares instrumental-variable estimation.
- Added ARIMA/SARIMA fitting and forecasting.
- Added event-study indicators with unit and calendar-time effects.
- Added Ramsey RESET and Jarque-Bera specification diagnostics.
- Added reproducible return, drawdown and residual plots.
- Added a complete API reference under `docs/API.md`.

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
