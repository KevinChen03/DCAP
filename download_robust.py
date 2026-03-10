# download_robust.py
import pandas as pd
import yfinance as yf
from fredapi import Fred
import os
import time
import config

FRED_API_KEY = 'YOUR_API_KEY_HERE'


def try_load_local_fred_data():
    """
    优先从本地加载FRED CSV，并在加载后立刻将其重采样为月度数据。
    """
    print("\n-> 正在尝试从本地 'csv_data' 文件夹加载宏观数据...")

    all_macro_data = {}
    missing_files = []

    for series_id, col_name in config.MACRO_SERIES_IDS.items():
        file_path = os.path.join(config.CSV_DATA_DIR, f"{series_id}.csv")
        if os.path.exists(file_path):
            print(f"   -> 找到了 {series_id}.csv")
            df = pd.read_csv(
                file_path,
                index_col='observation_date',
                parse_dates=True,
                na_values='.'
            )

            # --- 终极修复：强制将所有数据重采样为月度频率 ---
            # 无论原始数据是日度还是月度，都统一为月度，并取月末值
            df_monthly = df.resample('M').last()
            # --- 修复结束 ---

            all_macro_data[col_name] = df_monthly[series_id]
        else:
            print(f"   -> 警告: 未找到 {series_id}.csv")
            missing_files.append(series_id)

    if not missing_files:
        print(" -> 所有宏观数据均从本地加载并统一为月度频率！")
        macro_df = pd.DataFrame(all_macro_data)
        macro_df.index.name = 'DATE'
        macro_df.to_csv(os.path.join(config.CSV_DATA_DIR, 'all_macro_data.csv'))
        return True
    else:
        print(f" -> 部分宏观数据本地文件缺失，将尝试通过API下载。缺失: {', '.join(missing_files)}")
        return False


def download_fred_data_robustly(api_key: str):
    # ... (此函数无变化，为简洁省略)
    print("\n-> 正在通过官方API下载FRED宏观经济数据...")
    try:
        fred = Fred(api_key=api_key)
        all_macro_data = {}
        for series_id, col_name in config.MACRO_SERIES_IDS.items():
            print(f"   -> 正在获取: {series_id} ({col_name})")
            # API获取的数据已经是合适的频率，但为保险起见也重采样
            data = fred.get_series(series_id, start_date=config.DATA_START_DATE,
                                   end_date=config.DATA_END_DATE).resample('M').last()
            if data.empty: print(f"   -> 警告: {series_id} 未返回任何数据。")
            all_macro_data[col_name] = data
            time.sleep(0.5)
        macro_df = pd.DataFrame(all_macro_data)
        if macro_df.empty: raise ConnectionError("所有FRED宏观序列均未返回数据。")
        macro_df.index.name = 'DATE'
        macro_df.to_csv(os.path.join(config.CSV_DATA_DIR, 'all_macro_data.csv'))
        print(" -> 宏观经济数据已成功下载并保存。")
        return True
    except Exception as e:
        print(f"\n[严重错误] 通过API下载FRED数据时失败: {e}")
        return False


def download_yfinance_data():
    # ... (此函数无变化，为简洁省略)
    print("\n-> 正在下载Yahoo Finance市场数据...")
    all_tickers = list(set(config.ASSET_TICKERS + config.BENCHMARK_TICKERS + config.MARKET_TICKERS))
    monthly_data_dict, daily_data_dict = {}, {}
    for ticker in all_tickers:
        for i in range(5):
            try:
                print(f"   -> 正在下载 {ticker} (月度)...")
                data = yf.download(ticker, start=config.DATA_START_DATE, end=config.DATA_END_DATE, interval='1mo',
                                   auto_adjust=True, progress=False)
                if not data.empty: monthly_data_dict[ticker] = data; break
            except Exception as e:
                print(f"     下载失败: {e}, 5秒后重试..."); time.sleep(5)
    for ticker in all_tickers:
        for i in range(5):
            try:
                print(f"   -> 正在下载 {ticker} (日度)...")
                data = yf.download(ticker, start=config.DATA_START_DATE, end=config.DATA_END_DATE, interval='1d',
                                   auto_adjust=True, progress=False)
                if not data.empty: daily_data_dict[ticker] = data; break
            except Exception as e:
                print(f"     下载失败: {e}, 5秒后重试..."); time.sleep(5)
    if monthly_data_dict:
        monthly_df = pd.concat(monthly_data_dict, axis=1);
        monthly_df.columns = monthly_df.columns.swaplevel(0, 1)
        monthly_df.sort_index(axis=1, level=0, inplace=True)
        monthly_df.to_csv(os.path.join(config.CSV_DATA_DIR, 'all_monthly_market_data.csv'))
        print(" -> 月度市场数据已成功保存。")
    if daily_data_dict:
        daily_df = pd.concat(daily_data_dict, axis=1);
        daily_df.columns = daily_df.columns.swaplevel(0, 1)
        daily_df.sort_index(axis=1, level=0, inplace=True)
        daily_df.to_csv(os.path.join(config.CSV_DATA_DIR, 'all_daily_market_data.csv'))
        print(" -> 日度市场数据已成功保存。")
    return True


def run_all_downloads():
    print("--- 开始执行稳健的数据下载任务 ---")
    if not os.path.exists(config.CSV_DATA_DIR):
        os.makedirs(config.CSV_DATA_DIR)
    if not try_load_local_fred_data():
        if not download_fred_data_robustly(FRED_API_KEY):
            return
    download_yfinance_data()
    print("\n--- 所有数据下载任务完成！ ---")


if __name__ == '__main__':
    run_all_downloads()