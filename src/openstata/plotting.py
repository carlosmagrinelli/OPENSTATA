from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from .metrics import cumulative_returns
from .regression import OLSResult


def plot_returns(returns: pd.Series, path: str | Path, *, title: str = "Cumulative returns") -> Path:
    """Save a cumulative-return line chart."""
    destination = Path(path)
    fig, ax = plt.subplots(figsize=(9, 5))
    cumulative_returns(returns).plot(ax=ax)
    ax.set_title(title)
    ax.set_ylabel("Wealth index")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    return destination


def plot_drawdown(prices: pd.Series, path: str | Path, *, title: str = "Drawdown") -> Path:
    """Save a peak-to-trough drawdown chart."""
    destination = Path(path)
    values = pd.to_numeric(pd.Series(prices), errors="coerce").dropna()
    drawdown = values / values.cummax() - 1
    fig, ax = plt.subplots(figsize=(9, 5))
    drawdown.plot(ax=ax, color="tab:red")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_ylabel("Drawdown")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    return destination


def plot_residuals(result: OLSResult, path: str | Path, *, title: str = "Regression residuals") -> Path:
    """Save fitted values versus residuals for a fitted regression."""
    destination = Path(path)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(result.fitted_values, result.residuals, alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Fitted values")
    ax.set_ylabel("Residuals")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    return destination
