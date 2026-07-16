"""Walk-forward training and backtesting without future-data leakage."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from predict_and_optimize import run_prediction_and_optimization
from train import run_training_pipeline


def walk_forward_indices(dates: pd.DatetimeIndex, train_months: int, test_months: int):
    """Yield non-overlapping test windows preceded by their training history."""
    start = dates[0]
    while True:
        train_end = start + pd.DateOffset(months=train_months)
        test_start, test_end = train_end + pd.DateOffset(months=1), train_end + pd.DateOffset(months=1 + test_months)
        if test_end > dates[-1]: return
        yield start.normalize(), train_end.normalize(), test_start.normalize(), test_end.normalize()
        start += pd.DateOffset(months=test_months)


def run_backtest(start_date: str, end_date: str, output_filename: str | None = None, gamma_override: float | None = None) -> pd.DataFrame:
    """Run a retrain-and-rebalance simulation for the specified inclusive period."""
    features = pd.read_parquet(config.PROCESSED_DATA_DIR / "features.parquet")
    returns = pd.read_parquet(config.PROCESSED_DATA_DIR / "asset_returns.parquet")
    regimes = pd.read_parquet(config.PROCESSED_DATA_DIR / "regime_features.parquet")
    period_returns = returns.loc[start_date:end_date]
    if period_returns.empty:
        raise ValueError("The requested backtest period contains no return data.")
    windows = [window for window in walk_forward_indices(features.index, config.TRAIN_MONTHS, config.TEST_MONTHS) if window[2] <= pd.Timestamp(end_date) and window[3] >= pd.Timestamp(start_date)]
    if not windows:
        raise ValueError("No walk-forward windows overlap the requested period.")
    weights, records = np.full(period_returns.shape[1], 1 / period_returns.shape[1]), []
    for train_start, train_end, test_start, test_end in windows:
        run_training_pipeline(features.loc[train_start:train_end], returns.loc[train_start:train_end])
        for date in period_returns.loc[test_start:test_end].index:
            weights = run_prediction_and_optimization(features.loc[:date], returns.loc[:date], weights, regimes.loc[date].to_dict(), gamma_override)
            records.append({"Date": date, "Portfolio_Return": period_returns.loc[date] @ weights, **{f"Weight_{asset}": weight for asset, weight in zip(period_returns.columns, weights)}})
    result = pd.DataFrame(records).drop_duplicates("Date", keep="last").set_index("Date").sort_index()
    if output_filename:
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        result.to_csv(config.RESULTS_DIR / output_filename)
    return result
