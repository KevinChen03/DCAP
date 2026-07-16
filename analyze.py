"""Calculate standard backtest metrics and generate reproducible result charts."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config


def calculate_performance_metrics(returns: pd.Series, risk_free_rate: float = 0.02) -> dict[str, float]:
    """Return annualized return, risk, and drawdown statistics for monthly returns."""
    returns = returns.dropna()
    if returns.empty:
        return {"annualized_return": np.nan, "annualized_volatility": np.nan, "sharpe_ratio": np.nan, "sortino_ratio": np.nan, "calmar_ratio": np.nan, "max_drawdown": np.nan}
    years = len(returns) / 12
    annualized_return = (1 + returns).prod() ** (1 / years) - 1
    annualized_volatility = returns.std() * np.sqrt(12)
    downside_volatility = returns[returns < 0].std() * np.sqrt(12)
    equity = (1 + returns).cumprod()
    max_drawdown = (equity / equity.cummax() - 1).min()
    return {"annualized_return": annualized_return, "annualized_volatility": annualized_volatility, "sharpe_ratio": (annualized_return - risk_free_rate) / annualized_volatility if annualized_volatility else 0.0, "sortino_ratio": (annualized_return - risk_free_rate) / downside_volatility if downside_volatility else 0.0, "calmar_ratio": annualized_return / abs(max_drawdown) if max_drawdown else 0.0, "max_drawdown": max_drawdown}


def run_final_analysis(results: pd.DataFrame, plot_filename: str) -> None:
    """Save an equity curve and allocation history for a completed backtest."""
    if results.empty:
        raise ValueError("Cannot analyze an empty backtest result.")
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = calculate_performance_metrics(results["Portfolio_Return"])
    pd.Series(metrics, name="value").to_csv(config.RESULTS_DIR / plot_filename.replace(".png", "_metrics.csv"))
    figure, axis = plt.subplots(figsize=(12, 6))
    axis.plot((1 + results["Portfolio_Return"]).cumprod(), label="Strategy")
    axis.set(title="Strategy Equity Curve", xlabel="Date", ylabel="Growth of $1")
    axis.grid(); axis.legend(); figure.tight_layout(); figure.savefig(config.RESULTS_DIR / plot_filename); plt.close(figure)
    weights = results.filter(like="Weight_").rename(columns=lambda value: value.removeprefix("Weight_"))
    if not weights.empty:
        figure, axis = plt.subplots(figsize=(12, 6)); axis.stackplot(weights.index, weights.to_numpy().T, labels=weights.columns)
        axis.set(title="Portfolio Weights", xlabel="Date", ylabel="Weight", ylim=(0, 1)); axis.legend(loc="upper left"); figure.tight_layout()
        figure.savefig(config.RESULTS_DIR / plot_filename.replace(".png", "_weights.png")); plt.close(figure)
