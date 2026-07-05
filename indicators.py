"""Indicator calculations for the backtesting engine.

Provides a small set of indicator functions/classes.

Unit-test-ready:
- SMA calculation is a pure function.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Compute simple moving average (SMA).

    Parameters
    ----------
    series : pd.Series
        Input time series.
    window : int
        Lookback window.

    Returns
    -------
    pd.Series
        SMA values aligned to the input index.
    """

    if window <= 0:
        raise ValueError("window must be a positive integer")
    return series.rolling(window=window, min_periods=window).mean()


@dataclass(frozen=True)
class SMAConfig:
    """Configuration for SMA periods."""

    fast_window: int = 20
    slow_window: int = 50


class Indicators:
    """Compute indicators used by strategies."""

    def __init__(self, config: SMAConfig | None = None) -> None:
        self._config = config or SMAConfig()

    def compute(self, data: pd.DataFrame) -> pd.DataFrame:
        """Compute SMA indicators for the given data.

        Expected columns
        ------------------
        data['price'] : float

        Returns
        -------
        pd.DataFrame
            DataFrame with added columns: 'sma_fast' and 'sma_slow'.
        """

        if "price" not in data.columns:
            raise KeyError("data must contain a 'price' column")

        out = data.copy()
        out["sma_fast"] = sma(out["price"], self._config.fast_window)
        out["sma_slow"] = sma(out["price"], self._config.slow_window)
        return out

