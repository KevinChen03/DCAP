# check_data.py
import pandas as pd
import os
import config


def run_data_check():
    """
    一个独立的诊断脚本，用于深入检查关键宏观数据文件的内容和质量。
    """
    print("--- 开始执行数据文件诊断 ---")

    macro_file_path = os.path.join(config.CSV_DATA_DIR, 'all_macro_data.csv')

    print(f"\n正在检查文件: {macro_file_path}")

    if not os.path.exists(macro_file_path):
        print("[错误] 文件不存在！请先确保已成功运行过一次 main.py 以生成该文件。")
        return

    try:
        # 加载宏观数据总表
        macro_df = pd.read_csv(macro_file_path, index_col='DATE', parse_dates=True)
        print("文件加载成功。")

        # 定义我们需要法医分析的关键指标
        key_indicators = {
            'CPI_Index': 'CPIAUCSL',
            'CFNAI': 'CFNAI'
        }

        print("\n--- 关键指标诊断报告 ---")

        for col_name, series_id in key_indicators.items():
            print("\n" + "=" * 30)
            print(f" 正在分析列: '{col_name}' (来源于 FRED ID: {series_id})")
            print("=" * 30)

            if col_name in macro_df.columns:
                series = macro_df[col_name]

                print(f"数据类型 (dtype): {series.dtype}")
                print(f"总行数: {len(series)}")
                print(f"有效数值数量: {series.count()}")
                print(f"空值 (NaN) 数量: {series.isnull().sum()}")

                if series.count() > 0:
                    print("\n前5个有效值:")
                    print(series.dropna().head())
                    print("\n后5个有效值:")
                    print(series.dropna().tail())
                else:
                    print("\n[!!!] 结论: 此列完全为空或不包含任何有效数值！")
            else:
                print(f"\n[!!!] 结论: 在 all_macro_data.csv 文件中找不到 '{col_name}' 这一列！")

    except Exception as e:
        print(f"\n读取或分析文件时发生严重错误: {e}")


if __name__ == '__main__':
    run_data_check()