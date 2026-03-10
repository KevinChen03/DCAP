# feature_engineering.py
import pandas as pd
import numpy as np
import os
import config


def compute_rolling_features(returns: pd.DataFrame) -> pd.DataFrame:
    feats = pd.DataFrame(index=returns.index)
    for col in returns.columns:
        feats[f'{col}_mom3m'] = (1 + returns[col]).rolling(3).apply(np.prod, raw=True) - 1
        feats[f'{col}_mom6m'] = (1 + returns[col]).rolling(6).apply(np.prod, raw=True) - 1
        feats[f'{col}_vol12m'] = returns[col].rolling(12).std() * np.sqrt(12)
    return feats


def run_feature_engineering():
    print("--- 开始执行特征工程流程 ---")
    try:
        market_path = os.path.join(config.CSV_DATA_DIR, 'all_monthly_market_data.csv')
        macro_path = os.path.join(config.CSV_DATA_DIR, 'all_macro_data.csv')
        market_data = pd.read_csv(market_path, header=[0, 1], index_col=0, parse_dates=False)
        macro_data = pd.read_csv(macro_path, index_col='DATE', parse_dates=False)
    except FileNotFoundError as e:
        print(f"\n[错误] 原始数据文件未找到: {e}");
        return

    print(" -> 正在清理和标准化日期索引...")
    market_data.index = pd.to_datetime(market_data.index, errors='coerce')
    macro_data.index = pd.to_datetime(macro_data.index, errors='coerce')
    market_data = market_data[market_data.index.notna()]
    macro_data = macro_data[macro_data.index.notna()]
    market_data.index = market_data.index.to_period('M').to_timestamp('M')
    macro_data.index = macro_data.index.to_period('M').to_timestamp('M')
    print(" -> 日期索引清理和标准化完成。")

    print(" -> 正在移除重复的日期索引...")
    market_data = market_data[~market_data.index.duplicated(keep='last')]
    macro_data = macro_data[~macro_data.index.duplicated(keep='last')]
    print(" -> 重复索引移除完成。")

    # --- 计算平滑后的增长指标 ---
    print(" -> 正在计算平滑后的增长指标 (CFNAI Moving Average)...")
    if 'CFNAI' in macro_data.columns:
        macro_data['CFNAI_MA'] = macro_data['CFNAI'].rolling(window=config.GROWTH_INDICATOR_SMOOTHING).mean()
    else:
        macro_data['CFNAI_MA'] = np.nan


    price_data = market_data.get('Close', pd.DataFrame())
    price_data = price_data.apply(pd.to_numeric, errors='coerce')
    etf_returns = price_data[config.ASSET_TICKERS].pct_change(fill_method=None).rename(columns=lambda t: f"{t}_ret")
    rate_returns = pd.DataFrame(index=macro_data.index)
    rate_returns['TBill_ret'] = macro_data['3M_TBill'] / 12 / 100
    rate_returns['Deposit_ret'] = macro_data['Fed_Funds'] / 12 / 100
    all_returns_df = etf_returns.join(rate_returns, how='outer')

    if 'CPI_Index' in macro_data.columns:
        macro_data['CPI_YoY'] = macro_data['CPI_Index'].pct_change(12, fill_method=None) * 100
        base_features = macro_data.drop(columns=['CPI_Index'], errors='ignore')
    else:
        macro_data['CPI_YoY'] = np.nan;
        base_features = macro_data.copy()

    if 'Fed_Funds' in macro_data.columns:
        macro_data['Fed_Funds_mom'] = macro_data['Fed_Funds'].diff(config.INFLATION_FED_FUNDS_LOOKBACK)
    else:
        macro_data['Fed_Funds_mom'] = np.nan

    market_indicators_data = price_data[config.MARKET_TICKERS].rename(
        columns={'^VIX': 'VIX', '^MOVE': 'MOVE', 'DBC': 'DBC'})
    dbc_ret = price_data[['DBC']].pct_change(fill_method=None).rename(columns={'DBC': 'DBC_ret'})
    commodity_features = pd.DataFrame(index=dbc_ret.index)
    commodity_features['DBC_mom3m'] = (1 + dbc_ret['DBC_ret']).rolling(3).apply(np.prod, raw=True) - 1
    commodity_features['DBC_mom6m'] = (1 + dbc_ret['DBC_ret']).rolling(6).apply(np.prod, raw=True) - 1
    market_features = base_features.join(market_indicators_data, how='outer').join(commodity_features, how='outer')

    rolling_features = compute_rolling_features(all_returns_df)
    all_features_df = market_features.join(rolling_features, how='left')

    # --- 最终升级：状态识别使用平滑后的 CFNAI_MA ---
    regime_cols = ['VIX', 'Yield_Curve', 'CPI_YoY', 'CFNAI_MA', 'Fed_Funds_mom', 'MOVE']
    features_for_regime_df = pd.DataFrame(index=all_features_df.index)
    for col in regime_cols:
        if col in all_features_df.columns:
            features_for_regime_df[col] = all_features_df[col]
        else:
            features_for_regime_df[col] = np.nan


    features_for_regime_df.ffill(inplace=True)
    features_for_regime_df.dropna(how='all', inplace=True)

    all_returns_df.dropna(axis='columns', how='all', inplace=True)
    all_features_df.dropna(axis='columns', how='all', inplace=True)

    combined_df = all_returns_df.join(all_features_df, how='inner')
    feature_columns = all_features_df.columns.tolist()
    combined_df[feature_columns] = combined_df[feature_columns].shift(1)

    combined_df.ffill(inplace=True)
    combined_df.dropna(inplace=True)

    if combined_df.empty: print("\n[错误] 在特征工程处理后，没有数据剩下。"); return

    final_returns_df = combined_df[all_returns_df.columns]
    final_features_df = combined_df[feature_columns]

    if not os.path.exists(config.DATA_DIR): os.makedirs(config.DATA_DIR)
    final_returns_df.to_parquet(os.path.join(config.DATA_DIR, 'asset_returns.parquet'))
    final_features_df.to_parquet(os.path.join(config.DATA_DIR, 'features.parquet'))
    features_for_regime_df.to_parquet(os.path.join(config.DATA_DIR, 'regime_features.parquet'))

    print("\n--- 特征工程完成 ---")
    print(f"数据范围: {final_returns_df.index.min().date()} 到 {final_returns_df.index.max().date()}")
    print(f"有效资产: {final_returns_df.columns.tolist()}")
    print(f"模型特征数量: {len(final_features_df.columns)}")
    print(f"状态判断特征数量: {len(features_for_regime_df.columns)}")


if __name__ == '__main__':
    run_feature_engineering()