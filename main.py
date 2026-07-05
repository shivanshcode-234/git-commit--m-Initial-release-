"""Main entry point for the AAPL SMA crossover backtesting engine.

This script wires together the modular components:
- DataLoader: downloads market data
- Indicators: computes SMA20/SMA50
- SMACrossoverStrategy: generates buy/sell crossover signals
- Portfolio: simulates a long-only backtest with $10,000 initial capital
- Metrics: computes performance statistics
- Visualizer: saves plots to images/
"""

from __future__ import annotations

from pathlib import Path

from data_loader import DataLoader, DataLoaderConfig
from indicators import Indicators
from metrics import compute_all
from portfolio import Portfolio, PortfolioConfig
from strategy import SMACrossoverStrategy
from visualization import Visualizer


def run_backtest() -> None:
    """Run the SMA crossover backtest and output metrics + plots."""

    project_root = Path(__file__).resolve().parent
    images_dir = project_root / "images"

    loader = DataLoader(DataLoaderConfig(ticker="AAPL", period="5y", interval="1d"))
    indicators = Indicators()
    strategy = SMACrossoverStrategy(fast_col="sma_fast", slow_col="sma_slow")
    portfolio = Portfolio(PortfolioConfig(initial_capital=10_000.0))
    visualizer = Visualizer(images_dir=images_dir)

    data = loader.download()
    data = indicators.compute(data)
    data = strategy.generate_signals(data)

    equity_df, trades = portfolio.run(data)

    metrics = compute_all(
        equity_curve=equity_df["equity"],
        risk_free_rate_annual=0.0,
        trading_days_per_year=252,
    )

    # Print summary
    print("AAPL SMA Crossover Backtest (Long-only)")
    print("-" * 42)
    print(f"Initial capital: $10,000.00")
    print(f"Total Return: {metrics.total_return * 100.0:.2f}%")
    print(f"CAGR: {metrics.cagr * 100.0:.2f}%")
    print(f"Sharpe Ratio: {metrics.sharpe_ratio:.4f}")
    print(f"Maximum Drawdown: {metrics.max_drawdown * 100.0:.2f}%")
    print(f"Number of trades: {len(trades)}")

    # Plots
    visualizer.plot_sma_signals(data=data, ticker="AAPL")
    visualizer.plot_equity_curve(equity_curve=equity_df["equity"], initial_capital=10_000.0)


if __name__ == "__main__":
    run_backtest()

