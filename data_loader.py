"""Data loading utilities for the backtesting engine.

This module is responsible for downloading market data using yfinance
and returning a cleaned pandas DataFrame suitable for indicator
calculation and backtesting.

Assumptions:
- We use the Adjusted Close price if available, otherwise fallback to Close.
- We return a DataFrame with columns: ['price'] and the original index
  as a DatetimeIndex.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Final

import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class DataLoaderConfig:
    """Configuration for downloading data."""

    ticker: str = "AAPL"
    period: str = "5y"
    interval: str = "1d"


class DataLoader:
    """Downloads and prepares market data for the backtester."""

    _ADJ_CLOSE_COL: Final[str] = "Adj Close"
    _CLOSE_COL: Final[str] = "Close"

    def __init__(self, config: DataLoaderConfig | None = None) -> None:
        self._config = config or DataLoaderConfig()

    def download(self) -> pd.DataFrame:
        """Download historical OHLCV data and return a DataFrame with a single price column.

        Returns
        -------
        pd.DataFrame
            DataFrame indexed by date/time with a single column 'price'.

        Raises
        ------
        ValueError
            If downloaded data is empty or does not contain required columns.
        """

        df = yf.download(
            tickers=self._config.ticker,
            period=self._config.period,
            interval=self._config.interval,
            auto_adjust=False,
            progress=False,
        )

        if df is None or df.empty:
            raise ValueError(f"No data downloaded for ticker={self._config.ticker!r}")

        # yfinance may return either:
        # 1) Single-index columns: ['Open','High','Low','Close','Adj Close', ...]
        # 2) MultiIndex columns: [('Open', 'AAPL'), ('Close','AAPL'), ...]
        price: pd.Series
        if isinstance(df.columns, pd.MultiIndex):
            # Prefer Adj Close
            if ("Adj Close", self._config.ticker) in df.columns:
                price = df[("Adj Close", self._config.ticker)]
            elif ("Close", self._config.ticker) in df.columns:
                price = df[("Close", self._config.ticker)]
            else:
                raise ValueError(
                    "Downloaded data does not contain 'Adj Close' or 'Close' for the requested ticker. "
                    f"Columns found: {list(df.columns)}"
                )
        else:
            if "Adj Close" in df.columns:
                price = df["Adj Close"]
            elif "Close" in df.columns:
                price = df["Close"]
            else:
                raise ValueError(
                    "Downloaded data does not contain 'Adj Close' or 'Close'. "
                    f"Columns found: {list(df.columns)}"
                )

        out = pd.DataFrame({"price": price}).dropna()
        if out.empty:
            raise ValueError("Downloaded price series is empty after dropping NaNs.")

        return out



def align_to_trading_days(df: pd.DataFrame, start: datetime | None = None) -> pd.DataFrame:
    """Optional helper to align/trim a DataFrame to a start date.

    This function is unit-test-ready and useful in scenarios where tests
    supply dataframes.

    Parameters
    ----------
    df : pd.DataFrame
        Input data indexed by DatetimeIndex.
    start : datetime | None
        If provided, filter rows with index >= start.

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame.
    """

    if start is None:
        return df
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("df must be indexed by a pandas.DatetimeIndex")
    return df.loc[df.index >= start].copy()

