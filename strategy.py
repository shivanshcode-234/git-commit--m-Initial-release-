"""Trading strategy logic.

Implements a long-only SMA crossover strategy.

Signals
-------
- Buy  when SMA20 crosses above SMA50.
- Sell when SMA20 crosses below SMA50.

Rules enforced by Portfolio/engine (as per requirements):
- Only one open position at a time.
- Ignore repeated Buy while invested.
- Ignore repeated Sell while in cash.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class Signal:
    """Represents buy/sell signals at a point in time."""

    buy: bool
    sell: bool


class SMACrossoverStrategy:
    """SMA crossover strategy producing buy/sell events."""

    def __init__(self, fast_col: str = "sma_fast", slow_col: str = "sma_slow") -> None:
        self._fast_col = fast_col
        self._slow_col = slow_col

    def generate_signals(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate buy/sell signals based on SMA crossovers.

        Parameters
        ----------
        data : pd.DataFrame
            Must contain columns [fast_col, slow_col].

        Returns
        -------
        pd.DataFrame
            Adds boolean columns: 'buy_signal' and 'sell_signal'.
        """

        if self._fast_col not in data.columns or self._slow_col not in data.columns:
            raise KeyError(
                f"data must contain columns {self._fast_col!r} and {self._slow_col!r}"
            )

        fast = data[self._fast_col]
        slow = data[self._slow_col]

        # Cross above: fast_t > slow_t and fast_{t-1} <= slow_{t-1}
        prev_fast = fast.shift(1)
        prev_slow = slow.shift(1)

        buy = (fast > slow) & (prev_fast <= prev_slow)
        sell = (fast < slow) & (prev_fast >= prev_slow)

        out = data.copy()
        out["buy_signal"] = buy.fillna(False)
        out["sell_signal"] = sell.fillna(False)
        return out

