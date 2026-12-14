# openstata

A simple, transparent Python statistical package for financial time series. The first release focuses on reusable building blocks rather than black-box forecasts: returns, descriptive statistics, annualized volatility, Sharpe ratio, historical VaR, maximum drawdown, and correlation matrices.

This project is educational and analytical software. It is not investment advice, a trading system, or a guarantee of future results.

## Installation

```bash
python -m pip install openstata
```

For development:

```bash
git clone https://github.com/gmontanher/openstata.git
cd openstata
python -m pip install -e '.[dev]'
python -m pytest
```

## Python API

```python
import pandas as pd
from openstata import max_drawdown, returns, sharpe_ratio, volatility

prices = pd.Series([100, 102, 101, 105, 103])
period_returns = returns(prices)

print(volatility(period_returns))
print(sharpe_ratio(period_returns))
print(max_drawdown(prices))
```

## Command line

Given a CSV with a `close` column:

```bash
openstata prices.csv --column close --returns
```

The CLI prints descriptive statistics, annualized volatility, Sharpe ratio, 95% historical VaR, and maximum drawdown when prices are supplied.

## Method notes

- Simple returns use `P_t / P_(t-1) - 1`.
- Log returns use `log(P_t) - log(P_(t-1))`.
- Volatility uses sample standard deviation annualized by `sqrt(periods_per_year)`.
- Sharpe uses a constant annual risk-free rate converted to the periodic rate.
- Historical VaR is reported as a positive loss threshold.
- Maximum drawdown is reported as a negative peak-to-trough percentage.

These conventions are intentionally visible in the source so users can audit or adapt them.

## Contributing

Contributions are welcome. Please add tests for behavior changes, explain statistical assumptions in the pull request, and run `python -m pytest` before submitting. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).
