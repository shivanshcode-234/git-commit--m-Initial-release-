"""Performance metrics for the backtesting engine.

Implements:
- Total Return
- CAGR
- Sharpe Ratio
- Maximum Drawdown

All functions are written to be unit-test-ready.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Metrics:
    """Container for backtest metrics."""

    total_return: float
    cagr: float
    sharpe_ratio: float
    max_drawdown: float


def total_return(equity: pd.Series) -> float:
    """Compute total return from an equity curve."""

    if equity.empty:
        raise ValueError("equity series is empty")

    start = float(equity.iloc[0])
    end = float(equity.iloc[-1])
    if start == 0:
        raise ValueError("equity start value is 0; cannot compute return")

    return (end / start) - 1.0


def cagr(equity: pd.Series, trading_days_per_year: int = 252) -> float:
    """Compute compound annual growth rate."""

    if equity.empty:
        raise ValueError("equity series is empty")

    start_val = float(equity.iloc[0])
    end_val = float(equity.iloc[-1])
    if start_val <= 0:
        raise ValueError("equity start value must be > 0")

    n_days = equity.shape[0]
    years = n_days / trading_days_per_year
    if years <= 0:
        raise ValueError("not enough data to compute CAGR")

    return (end_val / start_val) ** (1.0 / years) - 1.0


def sharpe_ratio(
    equity: pd.Series,
    risk_free_rate_annual: float = 0.0,
    trading_days_per_year: int = 252,
) -> float:
    """Compute Sharpe ratio using daily returns.

    Parameters
    ----------
    equity : pd.Series
        Equity curve.
    risk_free_rate_annual : float
        Annual risk-free rate (e.g., 0.02 for 2%).
    trading_days_per_year : int
        Trading days per year.
    """

    if equity.empty:
        raise ValueError("equity series is empty")

    daily_returns = equity.pct_change().dropna()
    if daily_returns.empty:
        return 0.0

    rf_daily = risk_free_rate_annual / trading_days_per_year
    excess = daily_returns - rf_daily

    vol = float(excess.std(ddof=1))
    if vol == 0.0:
        return 0.0

    mean = float(excess.mean())
    sharpe_daily = mean / vol
    return sharpe_daily * np.sqrt(trading_days_per_year)


def max_drawdown(equity: pd.Series) -> float:
    """Compute maximum drawdown (as a negative number, e.g. -0.25)."""

    if equity.empty:
        raise ValueError("equity series is empty")

    running_max = equity.cummax()
    dd = (equity / running_max) - 1.0
    return float(dd.min())


def compute_all(
    equity_curve: pd.Series,
    risk_free_rate_annual: float = 0.0,
    trading_days_per_year: int = 252,
) -> Metrics:
    """Compute all required metrics."""

    tr = total_return(equity_curve)
    cg = cagr(equity_curve, trading_days_per_year=trading_days_per_year)
    sh = sharpe_ratio(
        equity_curve,
        risk_free_rate_annual=risk_free_rate_annual,
        trading_days_per_year=trading_days_per_year,
    )
    md = max_drawdown(equity_curve)
    return Metrics(total_return=tr, cagr=cg, sharpe_ratio=sh, max_drawdown=md)

