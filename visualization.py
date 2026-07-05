"""Visualization utilities.

Creates plots for:
- Stock price
- SMA20 and SMA50
- Buy and Sell markers
- Equity curve

Plots are saved into the provided images directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


@dataclass(frozen=True)
class VisualizationConfig:
    """Plot configuration."""

    dpi: int = 150
    figsize: tuple[int, int] = (12, 6)


class Visualizer:
    """Plot backtest results."""

    def __init__(self, images_dir: str | Path, config: VisualizationConfig | None = None) -> None:
        self._images_dir = Path(images_dir)
        self._images_dir.mkdir(parents=True, exist_ok=True)
        self._config = config or VisualizationConfig()

    def plot_sma_signals(
        self,
        data: pd.DataFrame,
        ticker: str,
        fast_col: str = "sma_fast",
        slow_col: str = "sma_slow",
        buy_col: str = "buy_signal",
        sell_col: str = "sell_signal",
    ) -> Path:
        """Plot price + SMAs + buy/sell signals."""

        required = {"price", fast_col, slow_col, buy_col, sell_col}
        missing = required - set(data.columns)
        if missing:
            raise KeyError(f"data missing required columns: {sorted(missing)}")

        df = data.copy()

        fig, ax = plt.subplots(figsize=self._config.figsize)

        ax.plot(df.index, df["price"], label=f"{ticker} Price", color="black", linewidth=1)
        ax.plot(df.index, df[fast_col], label="SMA20", color="#1f77b4", linewidth=1.5)
        ax.plot(df.index, df[slow_col], label="SMA50", color="#ff7f0e", linewidth=1.5)

        buy_mask = df[buy_col].fillna(False)
        sell_mask = df[sell_col].fillna(False)

        ax.scatter(
            df.index[buy_mask],
            df.loc[buy_mask, "price"],
            marker="^",
            color="green",
            label="Buy",
            s=80,
            zorder=5,
        )
        ax.scatter(
            df.index[sell_mask],
            df.loc[sell_mask, "price"],
            marker="v",
            color="red",
            label="Sell",
            s=80,
            zorder=5,
        )

        ax.set_title(f"{ticker} SMA Crossover Signals")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.legend(loc="best")

        # Improve date formatting if index is DatetimeIndex
        if pd.api.types.is_datetime64_any_dtype(df.index.dtype):
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))

        out_path = self._images_dir / "sma_signals.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=self._config.dpi)
        plt.close(fig)
        return out_path

    def plot_equity_curve(self, equity_curve: pd.Series, initial_capital: float) -> Path:
        """Plot equity curve."""

        if equity_curve.empty:
            raise ValueError("equity_curve is empty")

        fig, ax = plt.subplots(figsize=self._config.figsize)
        ax.plot(equity_curve.index, equity_curve.values, label="Equity Curve", color="#2ca02c", linewidth=1.8)
        ax.axhline(initial_capital, color="gray", linestyle="--", linewidth=1, label="Initial Capital")

        ax.set_title("Equity Curve")
        ax.set_xlabel("Date")
        ax.set_ylabel("Equity ($)")
        ax.legend(loc="best")

        if pd.api.types.is_datetime64_any_dtype(equity_curve.index.dtype):
            ax.xaxis.set_major_locator(mdates.AutoDateLocator())
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))

        out_path = self._images_dir / "equity_curve.png"
        fig.tight_layout()
        fig.savefig(out_path, dpi=self._config.dpi)
        plt.close(fig)
        return out_path

