"""Construct lagged model features and regime indicators from downloaded data."""

import numpy as np
import pandas as pd

import config


def compute_rolling_features(returns: pd.DataFrame) -> pd.DataFrame:
    """Create trailing momentum and annualized volatility features per asset."""
    features = pd.DataFrame(index=returns.index)
    for column in returns:
        features[f"{column}_mom3m"] = (1 + returns[column]).rolling(3).apply(np.prod, raw=True) - 1
        features[f"{column}_mom6m"] = (1 + returns[column]).rolling(6).apply(np.prod, raw=True) - 1
        features[f"{column}_vol12m"] = returns[column].rolling(12).std() * np.sqrt(12)
    return features


def run_feature_engineering() -> None:
    """Write processed returns, forecasting features, and regime features to disk."""
    market_path = config.RAW_DATA_DIR / "all_monthly_market_data.csv"
    macro_path = config.RAW_DATA_DIR / "all_macro_data.csv"
    if not market_path.exists() or not macro_path.exists():
        raise FileNotFoundError("Raw market and macro data are required. Run download_robust.py first.")
    market = pd.read_csv(market_path, header=[0, 1], index_col=0)
    macro = pd.read_csv(macro_path, index_col="DATE")
    for frame in (market, macro):
        frame.index = pd.to_datetime(frame.index, errors="coerce").to_period("M").to_timestamp("M")
        frame.drop(frame.index[frame.index.isna()], inplace=True)
        frame.drop(index=frame.index[frame.index.duplicated(keep="last")], inplace=True)
    prices = market["Close"].apply(pd.to_numeric, errors="coerce")
    returns = prices[config.ASSET_TICKERS].pct_change(fill_method=None).rename(columns=lambda ticker: f"{ticker}_ret")
    returns = returns.join(pd.DataFrame({"TBill_ret": macro["3M_TBill"] / 1200, "Deposit_ret": macro["Fed_Funds"] / 1200}), how="outer")
    macro["CFNAI_MA"] = macro.get("CFNAI", pd.Series(index=macro.index, dtype=float)).rolling(config.GROWTH_INDICATOR_SMOOTHING).mean()
    macro["CPI_YoY"] = macro["CPI_Index"].pct_change(12, fill_method=None).mul(100)
    macro["Fed_Funds_mom"] = macro["Fed_Funds"].diff(config.INFLATION_FED_FUNDS_LOOKBACK)
    indicators = prices[config.MARKET_TICKERS].rename(columns={"^VIX": "VIX", "^MOVE": "MOVE"})
    dbc_returns = prices["DBC"].pct_change(fill_method=None)
    commodities = pd.DataFrame({"DBC_mom3m": (1 + dbc_returns).rolling(3).apply(np.prod, raw=True) - 1, "DBC_mom6m": (1 + dbc_returns).rolling(6).apply(np.prod, raw=True) - 1})
    feature_inputs = macro.drop(columns="CPI_Index").join(indicators, how="outer").join(commodities, how="outer")
    features = feature_inputs.join(compute_rolling_features(returns), how="left")
    regimes = features.reindex(columns=["VIX", "Yield_Curve", "CPI_YoY", "CFNAI_MA", "Fed_Funds_mom", "MOVE"]).ffill().dropna(how="all")
    combined = returns.join(features, how="inner")
    feature_columns = features.columns
    combined.loc[:, feature_columns] = combined[feature_columns].shift(1).ffill()
    combined = combined.dropna()
    if combined.empty:
        raise ValueError("No rows remain after aligning and lagging the input data.")
    config.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    combined[returns.columns].to_parquet(config.PROCESSED_DATA_DIR / "asset_returns.parquet")
    combined[feature_columns].to_parquet(config.PROCESSED_DATA_DIR / "features.parquet")
    regimes.to_parquet(config.PROCESSED_DATA_DIR / "regime_features.parquet")


if __name__ == "__main__":
    run_feature_engineering()
