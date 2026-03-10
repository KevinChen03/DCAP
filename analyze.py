# analyze.py
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import os
import config


def calculate_performance_metrics(returns, risk_free_rate=0.02):
    """
    计算一套完整的绩效指标
    """
    if returns.empty or returns.isnull().all():
        # 匹配指标数量
        return ['N/A'] * 6

    months_per_year = 12
    num_years = len(returns) / months_per_year
    if num_years == 0: return ['N/A'] * 6

    annualized_return = (1 + returns).prod() ** (1 / num_years) - 1
    annualized_volatility = returns.std() * np.sqrt(months_per_year)
    sharpe_ratio = (annualized_return - risk_free_rate) / annualized_volatility if annualized_volatility > 0 else 0
    negative_returns = returns[returns < 0]
    downside_std = negative_returns.std() * np.sqrt(months_per_year) if not negative_returns.empty else 0
    sortino_ratio = (annualized_return - risk_free_rate) / downside_std if downside_std > 0 else 0

    cumulative_returns = (1 + returns).cumprod()
    peak = cumulative_returns.expanding(min_periods=1).max()
    drawdown = (cumulative_returns - peak) / peak
    max_drawdown = drawdown.min()

    calmar_ratio = annualized_return / abs(max_drawdown) if max_drawdown < 0 else 0

    return [
        f"{annualized_return:.2%}", f"{annualized_volatility:.2%}",
        f"{sharpe_ratio:.2f}", f"{sortino_ratio:.2f}",
        f"{calmar_ratio:.2f}", f"{max_drawdown:.2%}"
    ]


def run_final_analysis(results_csv_path: str, plot_filename: str):
    print(f"\n--- 正在为 '{results_csv_path}' 运行最终的全面分析 ---")

    try:
        strategy_results = pd.read_csv(results_csv_path, index_col='Date', parse_dates=True)
        strategy_returns = strategy_results['Portfolio_Return']
    except FileNotFoundError:
        print(f"[错误] 回测结果文件未找到: {results_csv_path}")
        return

    start_date, end_date = strategy_results.index.min(), strategy_results.index.max()

    # 准备用于对比的完整资产收益数据
    try:
        full_asset_returns = pd.read_parquet(os.path.join(config.DATA_DIR, 'asset_returns.parquet'))
    except FileNotFoundError:
        print("[错误] 未找到 'asset_returns.parquet' 文件。无法进行单一资产对比。")
        full_asset_returns = pd.DataFrame()

    # 指标名称列表（已增加索提诺比率）
    metric_names = ['年化收益率', '年化波动率', '夏普比率', '索提诺比率', '卡玛比率', '最大回撤']

    # --- 1. 生成DCAP策略独立表现速览 ---
    print("\n" + "=" * 50)
    print("     DCAP 策略独立表现速览")
    print("=" * 50)
    dcap_metrics = calculate_performance_metrics(strategy_returns)
    dcap_summary_df = pd.DataFrame({'指标': metric_names, '值': dcap_metrics})
    print(dcap_summary_df.to_string(index=False))
    print("=" * 50)

    # --- 2. 生成策略与基准对比表 ---
    print("\n" + "=" * 50)
    print("     DCAP 策略 vs. 基准策略对比")
    print("=" * 50)
    print("-> 正在下载基准数据用于比较...")
    benchmark_tickers = config.BENCHMARK_TICKERS
    daily_prices = yf.download(benchmark_tickers, start=start_date, end=end_date, auto_adjust=True, progress=False)[
        'Close']
    monthly_returns = (1 + daily_prices.pct_change()).resample('ME').prod() - 1
    benchmark_60_40 = (monthly_returns['SPY'] * 0.6 + monthly_returns['AGG'] * 0.4).reindex(
        strategy_returns.index).ffill()
    benchmark_eq = full_asset_returns.reindex(strategy_returns.index).mean(axis=1).ffill()

    analysis_df = pd.DataFrame({
        'DCAP Strategy': strategy_returns,
        '60/40 Benchmark': benchmark_60_40,
        'Equal Weight': benchmark_eq
    }).dropna()

    comparison_metrics = {
        'DCAP Strategy': calculate_performance_metrics(analysis_df['DCAP Strategy']),
        '60/40 Benchmark': calculate_performance_metrics(analysis_df['60/40 Benchmark']),
        'Equal Weight': calculate_performance_metrics(analysis_df['Equal Weight'])
    }
    comparison_df = pd.DataFrame(comparison_metrics, index=metric_names)
    print(comparison_df.to_string())
    print("=" * 50)

    # --- 3. 生成单一资产表现对比表 ---
    if not full_asset_returns.empty:
        print("\n" + "=" * 50)
        print("     单一资产 '买入并持有' 表现对比")
        print("=" * 50)
        individual_asset_metrics = {}
        # 只选取在策略中实际使用的资产进行对比
        assets_in_strategy = [col.replace('_ret', '') for col in full_asset_returns.columns]

        for asset_col in full_asset_returns.columns:
            asset_returns_aligned = full_asset_returns[asset_col].reindex(strategy_returns.index).dropna()
            if not asset_returns_aligned.empty:
                individual_asset_metrics[asset_col] = calculate_performance_metrics(asset_returns_aligned)

        individual_df = pd.DataFrame(individual_asset_metrics, index=metric_names)
        print(individual_df.to_string())
        print("=" * 50)

    # --- 4. 生成可视化图表 ---
    # a) 净值曲线 (Equity Curve)
    cumulative_returns = (1 + analysis_df).cumprod()
    plt.style.use('default')
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.plot(cumulative_returns.index, cumulative_returns['DCAP Strategy'], label='DCAP策略 (TCN+CVaR)', linewidth=2.5)
    ax.plot(cumulative_returns.index, cumulative_returns['60/40 Benchmark'], label='60/40 基准', linestyle='--')
    ax.plot(cumulative_returns.index, cumulative_returns['Equal Weight'], label='等权重基准', linestyle=':')
    ax.set_title(f'净值曲线: 策略 vs. 基准 ({start_date.strftime("%Y-%m")} - {end_date.strftime("%Y-%m")})',
                 fontsize=16)
    ax.set_ylabel('累计收益')
    ax.set_xlabel('日期')
    ax.legend()
    ax.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(plot_filename)
    print(f"\n绩效对比图已保存至: '{plot_filename}'")
    plt.close(fig)

    # b) 资产权重动态变化图 (Stacked Area Chart)
    weight_cols = [col for col in strategy_results.columns if col.startswith('Weight_')]
    if not weight_cols:
        print("警告: 未在结果文件中找到权重信息，无法生成权重变化图。")
        return

    weights_df = strategy_results[weight_cols]
    weights_df.columns = [col.replace('Weight_', '') for col in weight_cols]

    fig, ax = plt.subplots(figsize=(14, 8))
    # 使用matplotlib的stackplot函数
    ax.stackplot(weights_df.index, weights_df.values.T, labels=weights_df.columns, alpha=0.8)

    ax.set_title(f'DCAP 策略动态资产权重变化 ({start_date.strftime("%Y-%m")} - {end_date.strftime("%Y-%m")})',
                 fontsize=16)
    ax.set_ylabel('资产权重')
    ax.set_xlabel('日期')
    ax.legend(loc='upper left')
    ax.grid(True)
    ax.set_ylim(0, 1)  # 确保Y轴在0到1之间
    plt.xticks(rotation=45)
    plt.tight_layout()

    weights_plot_filename = plot_filename.replace('.png', '_weights.png')
    plt.savefig(weights_plot_filename)
    print(f"资产权重动态变化图已保存至: '{weights_plot_filename}'")
    plt.close(fig)