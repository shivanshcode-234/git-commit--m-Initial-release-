"""Portfolio simulation for long-only backtesting.

This module simulates trades based on generated signals.

Assumptions (per requirements)
--------------------------------
- Initial capital: given by config
- Long-only; no leverage; no shorting
- Buy: invest 100% of available cash when a buy signal occurs
- Sell: liquidate entire position when a sell signal occurs
- No transaction costs/slippage/taxes
- Ignore repeated Buy signals while already invested
- Ignore repeated Sell signals while already in cash

The engine produces an equity curve and trade log.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PortfolioConfig:
    """Configuration for portfolio backtest."""

    initial_capital: float = 10_000.0


@dataclass
class Trade:
    """A completed trade event."""

    timestamp: pd.Timestamp
    action: str  # 'BUY' or 'SELL'
    price: float
    shares: float
    cash_after: float
    equity_after: float


class Portfolio:
    """Long-only portfolio backtester."""

    def __init__(self, config: PortfolioConfig | None = None) -> None:
        self._config = config or PortfolioConfig()

    @staticmethod
    def _safe_float(x: float | int) -> float:
        return float(x)

    def run(self, data_with_signals: pd.DataFrame) -> tuple[pd.DataFrame, list[Trade]]:
        """Run backtest and return equity curve.

        Parameters
        ----------
        data_with_signals : pd.DataFrame
            Must contain:
            - 'price'
            - 'buy_signal' (bool)
            - 'sell_signal' (bool)

        Returns
        -------
        tuple[pd.DataFrame, list[Trade]]
            equity_df contains columns: ['equity', 'cash', 'shares', 'position']
            trades contains trade events.
        """

        required = {"price", "buy_signal", "sell_signal"}
        missing = required - set(data_with_signals.columns)
        if missing:
            raise KeyError(f"Missing columns in data_with_signals: {sorted(missing)}")

        df = data_with_signals.copy()
        df = df.dropna(subset=["price"])

        cash = self._config.initial_capital
        shares = 0.0
        in_position = False

        equity_series: list[float] = []
        cash_series: list[float] = []
        shares_series: list[float] = []
        position_series: list[int] = []

        trades: list[Trade] = []

        for ts, row in df.iterrows():
            price = self._safe_float(row["price"])
            buy_signal = bool(row["buy_signal"])
            sell_signal = bool(row["sell_signal"])

            if buy_signal and not in_position:
                # Buy with all available cash
                shares = cash / price
                cash = 0.0
                in_position = True
                equity = shares * price
                trades.append(
                    Trade(
                        timestamp=ts,
                        action="BUY",
                        price=price,
                        shares=shares,
                        cash_after=cash,
                        equity_after=equity,
                    )
                )

            elif sell_signal and in_position:
                # Sell all shares
                cash = shares * price
                shares = 0.0
                in_position = False
                equity = cash
                trades.append(
                    Trade(
                        timestamp=ts,
                        action="SELL",
                        price=price,
                        shares=0.0,
                        cash_after=cash,
                        equity_after=equity,
                    )
                )

            # Mark-to-market equity
            equity = cash + shares * price

            equity_series.append(equity)
            cash_series.append(cash)
            shares_series.append(shares)
            position_series.append(1 if in_position else 0)

        equity_df = pd.DataFrame(
            {
                "equity": equity_series,
                "cash": cash_series,
                "shares": shares_series,
                "position": position_series,
            },
            index=df.index,
        )

        return equity_df, trades

