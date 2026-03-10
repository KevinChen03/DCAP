# backtest.py
import pandas as pd
import numpy as np
import os
from train import run_training_pipeline
from predict_and_optimize import run_prediction_and_optimization
import config


def walk_forward_indices(dates: pd.DatetimeIndex, train_months: int, test_months: int):
    start = dates[0]
    while True:
        train_end = start + pd.DateOffset(months=train_months);
        test_start = train_end + pd.DateOffset(months=1)
        test_end = test_start + pd.DateOffset(months=test_months)
        if test_end > dates[-1]: break
        yield start.normalize(), train_end.normalize(), test_start.normalize(), test_end.normalize()
        start += pd.DateOffset(months=test_months)


def run_backtest(start_date: str, end_date: str, output_filename: str) -> pd.DataFrame:
    print(f"--- 开始动态回测，期间: {start_date} 到 {end_date} ---")
    try:
        full_features_df = pd.read_parquet(os.path.join(config.DATA_DIR, 'features.parquet'))
        full_returns_df = pd.read_parquet(os.path.join(config.DATA_DIR, 'asset_returns.parquet'))
        full_regime_features_df = pd.read_parquet(os.path.join(config.DATA_DIR, 'regime_features.parquet'))
    except FileNotFoundError:
        print("[错误] 未找到数据，请先运行'feature_engineering.py'。"); return None

    backtest_returns_df = full_returns_df.loc[start_date:end_date]
    if backtest_returns_df.empty: print("[错误] 指定的回测日期范围内没有数据。"); return None

    asset_names = backtest_returns_df.columns.tolist();
    n_assets = len(asset_names)
    time_windows = list(walk_forward_indices(full_features_df.index, config.TRAIN_MONTHS, config.TEST_MONTHS))
    relevant_windows = [w for w in time_windows if
                        w[2] <= pd.to_datetime(end_date) and w[3] >= pd.to_datetime(start_date)]
    if not relevant_windows: print("[错误] 无法为该回测期间生成任何有效的时间窗口。"); return None

    print(
        f"回测设置: {config.TRAIN_MONTHS}个月训练, {config.TEST_MONTHS}个月测试。共找到 {len(relevant_windows)} 个相关窗口。")
    current_weights = np.full(n_assets, 1 / n_assets)
    backtest_records = []

    for i, (train_start, train_end, test_start, test_end) in enumerate(relevant_windows):
        print(f"\n--- 正在处理窗口 {i + 1}/{len(relevant_windows)} ---")
        run_training_pipeline(train_features_df=full_features_df.loc[train_start:train_end],
                              train_returns_df=full_returns_df.loc[train_start:train_end])
        decision_dates = backtest_returns_df.loc[test_start:test_end].index
        for decision_date in decision_dates:
            print(f"  -> 正在为 {decision_date.strftime('%Y-%m')} 月做决策...")
            features_for_prediction = full_features_df.loc[:decision_date]
            returns_for_scenario = full_returns_df.loc[:decision_date]
            latest_macro_features = full_regime_features_df.loc[decision_date].to_dict()
            optimal_weights = run_prediction_and_optimization(
                features_for_prediction_df=features_for_prediction,
                returns_for_scenario_df=returns_for_scenario,
                current_weights=current_weights,
                latest_macro_features=latest_macro_features
            )
            if optimal_weights is not None and not np.isnan(optimal_weights).any(): current_weights = optimal_weights
            record = {'Date': decision_date,
                      'Portfolio_Return': backtest_returns_df.loc[decision_date] @ current_weights}
            for asset_idx, asset_name in enumerate(asset_names): record[f'Weight_{asset_name}'] = current_weights[
                asset_idx]
            backtest_records.append(record)

    if not backtest_records: return None
    results_df = pd.DataFrame(backtest_records).set_index('Date')
    if output_filename:
        results_df.to_csv(output_filename);
        print(f"\n--- 回测完成。结果已保存至 '{output_filename}' ---")
    return results_df