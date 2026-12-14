from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .did import difference_in_differences
from .metrics import descriptive_stats, max_drawdown, returns, sharpe_ratio, value_at_risk, volatility
from .regression import gls, ols, wls
from .reporting import export_table

COMMANDS = {"metrics", "regress", "did"}


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise SystemExit(f"file not found: {path}")
    try:
        return pd.read_csv(path)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise SystemExit(f"could not read CSV {path}: {exc}") from exc


def _legacy_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Analyze a CSV column with openstata.")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--column", required=True)
    parser.add_argument("--returns", action="store_true")
    parser.add_argument("--risk-free-rate", type=float, default=0.0)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--periods-per-year", type=int, default=252)
    return parser


def _metrics_parser(subparsers):
    parser = subparsers.add_parser("metrics", help="analyze prices or returns")
    parser.add_argument("csv", type=Path)
    parser.add_argument("--column", required=True)
    parser.add_argument("--returns", action="store_true")
    parser.add_argument("--risk-free-rate", type=float, default=0.0)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--periods-per-year", type=int, default=252)
    return parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openstata", description="Reproducible statistics and econometrics for tabular data.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    _metrics_parser(subparsers)
    regress = subparsers.add_parser("regress", help="fit OLS, WLS or GLS from a CSV")
    regress.add_argument("csv", type=Path)
    regress.add_argument("--y", required=True)
    regress.add_argument("--x", nargs="+", required=True)
    regress.add_argument("--estimator", choices=["ols", "wls", "gls"], default="ols")
    regress.add_argument("--weights")
    regress.add_argument("--covariance", default="HC1", help="nonrobust, HC1 or HAC")
    regress.add_argument("--maxlags", type=int)
    regress.add_argument("--no-intercept", action="store_true")
    regress.add_argument("--format", choices=["text", "json", "csv"], default="text")
    regress.add_argument("--output", type=Path)
    did = subparsers.add_parser("did", help="estimate a 2x2 Difference-in-Differences model")
    did.add_argument("csv", type=Path)
    did.add_argument("--y", required=True)
    did.add_argument("--treated", required=True)
    did.add_argument("--post", required=True)
    did.add_argument("--format", choices=["text", "json", "csv"], default="text")
    did.add_argument("--output", type=Path)
    return parser


def _metrics(args: argparse.Namespace) -> int:
    frame = _read_csv(args.csv)
    if args.column not in frame:
        raise SystemExit(f"column not found: {args.column}")
    try:
        series = returns(frame[args.column]) if args.returns else frame[args.column]
        stats = descriptive_stats(series)
        print(stats.to_string())
        print(f"\nvolatility: {volatility(series, args.periods_per_year):.6f}")
        print(f"sharpe_ratio: {sharpe_ratio(series, args.risk_free_rate, args.periods_per_year):.6f}")
        print(f"value_at_risk_{args.confidence:.0%}: {value_at_risk(series, args.confidence):.6f}")
        if args.returns:
            print(f"max_drawdown: {max_drawdown(frame[args.column]):.6f}")
    except ValueError as exc:
        raise SystemExit(f"invalid input: {exc}") from exc
    return 0


def _regression_result(args: argparse.Namespace):
    frame = _read_csv(args.csv)
    columns = [args.y, *args.x]
    if args.weights:
        columns.append(args.weights)
    missing = [column for column in columns if column not in frame]
    if missing:
        raise SystemExit(f"columns not found: {', '.join(missing)}")
    X = frame[args.x]
    cov_kwds = {"maxlags": args.maxlags} if args.covariance.upper() == "HAC" and args.maxlags is not None else None
    if args.estimator == "wls":
        if not args.weights:
            raise SystemExit("--weights is required for WLS")
        return wls(frame[args.y], X, frame[args.weights], add_intercept=not args.no_intercept, cov_type=args.covariance, cov_kwds=cov_kwds)
    if args.estimator == "gls":
        return gls(frame[args.y], X, add_intercept=not args.no_intercept, cov_type=args.covariance, cov_kwds=cov_kwds)
    return ols(frame[args.y], X, add_intercept=not args.no_intercept, cov_type=args.covariance, cov_kwds=cov_kwds)


def _emit_result(result, args: argparse.Namespace) -> int:
    if args.format == "text":
        text = result.summary()
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text)
    elif args.format == "json":
        payload = {"coefficients": result.coefficients.reset_index(names="term").to_dict(orient="records"), "n_observations": result.n_observations, "r_squared": result.r_squared, "adjusted_r_squared": result.adjusted_r_squared, "covariance_type": result.covariance_type}
        text = json.dumps(payload, indent=2, default=str)
        if args.output:
            args.output.write_text(text, encoding="utf-8")
        else:
            print(text)
    else:
        if not args.output:
            raise SystemExit("--output is required with --format csv")
        export_table(result, args.output, format="csv")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Preserve the pre-0.4 invocation: openstata prices.csv --column close --returns.
    if argv and argv[0] not in COMMANDS and not argv[0].startswith("-"):
        return _metrics(_legacy_parser().parse_args(argv))
    args = build_parser().parse_args(argv)
    if args.command == "metrics":
        return _metrics(args)
    if args.command == "did":
        frame = _read_csv(args.csv)
        result = difference_in_differences(frame[args.y], frame[args.treated], frame[args.post])
        return _emit_result(result, args)
    try:
        return _emit_result(_regression_result(args), args)
    except ValueError as exc:
        raise SystemExit(f"invalid model: {exc}") from exc


if __name__ == "__main__":
    raise SystemExit(main())
