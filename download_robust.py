"""Download reproducible market and macroeconomic input data.

Set ``FRED_API_KEY`` only when local FRED CSV files are unavailable. Never place a
credential in source code or commit a local environment file.
"""

import os
import time

import pandas as pd
import yfinance as yf
from fredapi import Fred

import config


def load_local_fred_data() -> bool:
    """Build the consolidated macro file from all locally supplied FRED series."""
    series = {}
    missing = []
    for series_id, column_name in config.MACRO_SERIES_IDS.items():
        path = config.RAW_DATA_DIR / f"{series_id}.csv"
        if not path.exists():
            missing.append(series_id)
            continue
        frame = pd.read_csv(path, index_col="observation_date", parse_dates=True, na_values=".")
        series[column_name] = frame[series_id].resample("ME").last()
    if missing:
        print(f"Local FRED series missing: {', '.join(missing)}")
        return False
    output = pd.DataFrame(series)
    output.index.name = "DATE"
    output.to_csv(config.RAW_DATA_DIR / "all_macro_data.csv")
    return True


def download_fred_data(api_key: str) -> bool:
    """Download FRED series with the supplied runtime-only API key."""
    try:
        fred = Fred(api_key=api_key)
        series = {
            column_name: fred.get_series(series_id, start_date=config.DATA_START_DATE, end_date=config.DATA_END_DATE).resample("ME").last()
            for series_id, column_name in config.MACRO_SERIES_IDS.items()
        }
        output = pd.DataFrame(series)
        output.index.name = "DATE"
        output.to_csv(config.RAW_DATA_DIR / "all_macro_data.csv")
        return not output.empty
    except Exception as error:
        print(f"FRED download failed: {error}")
        return False


def download_yfinance_data(retries: int = 5) -> bool:
    """Download monthly and daily adjusted price histories from Yahoo Finance."""
    tickers = sorted(set(config.ASSET_TICKERS + config.BENCHMARK_TICKERS + config.MARKET_TICKERS))
    downloaded = {}
    for interval, filename in (("1mo", "all_monthly_market_data.csv"), ("1d", "all_daily_market_data.csv")):
        data_by_ticker = {}
        for ticker in tickers:
            for attempt in range(retries):
                try:
                    data = yf.download(ticker, start=config.DATA_START_DATE, end=config.DATA_END_DATE, interval=interval, auto_adjust=True, progress=False)
                    if not data.empty:
                        data_by_ticker[ticker] = data
                        break
                except Exception as error:
                    if attempt == retries - 1:
                        print(f"Could not download {ticker}: {error}")
                    time.sleep(2 ** attempt)
        if data_by_ticker:
            combined = pd.concat(data_by_ticker, axis=1)
            combined.columns = combined.columns.swaplevel(0, 1)
            combined.sort_index(axis=1, level=0, inplace=True)
            combined.to_csv(config.RAW_DATA_DIR / filename)
            downloaded[interval] = True
    return len(downloaded) == 2


def run_all_downloads() -> None:
    """Ensure local source data exist, then refresh market prices."""
    config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not load_local_fred_data():
        api_key = os.getenv("FRED_API_KEY")
        if not api_key:
            raise RuntimeError("FRED_API_KEY is required when local FRED CSV files are unavailable.")
        if not download_fred_data(api_key):
            raise RuntimeError("Unable to obtain FRED data.")
    if not download_yfinance_data():
        raise RuntimeError("Unable to obtain complete Yahoo Finance data.")


if __name__ == "__main__":
    run_all_downloads()
