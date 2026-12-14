from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .metrics import descriptive_stats, max_drawdown, returns, sharpe_ratio, value_at_risk, volatility


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run transparent financial statistics on a CSV column.")
    parser.add_argument("csv", type=Path, help="CSV file containing a numeric price or return column")
    parser.add_argument("--column", required=True, help="column to analyze")
    parser.add_argument("--returns", action="store_true", help="interpret the column as prices and compute simple returns first")
    parser.add_argument("--risk-free-rate", type=float, default=0.0, help="annual risk-free rate as a decimal (default: 0)")
    parser.add_argument("--confidence", type=float, default=0.95, help="historical VaR confidence (default: 0.95)")
    parser.add_argument("--periods-per-year", type=int, default=252)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.csv.is_file():
        raise SystemExit(f"file not found: {args.csv}")
    try:
        frame = pd.read_csv(args.csv)
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise SystemExit(f"could not read CSV {args.csv}: {exc}") from exc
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


if __name__ == "__main__":
    raise SystemExit(main())
