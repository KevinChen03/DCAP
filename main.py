# main.py
import pandas as pd
import itertools
import json
import os
from download_robust import run_all_downloads
from feature_engineering import run_feature_engineering
from backtest import run_backtest
from analyze import run_final_analysis, calculate_performance_metrics
import config
import time


def run_single_backtest_suite(run_stress_test=True):
    print("\n" + "=" * 50);
    print("      正在运行主要回测 (常规模式)      ");
    print("=" * 50)
    main_results_df = run_backtest(start_date=config.MAIN_BACKTEST_START_DATE, end_date=config.MAIN_BACKTEST_END_DATE,
                                   output_filename='backtest_results_main.csv')
    if main_results_df is not None: run_final_analysis(results_csv_path='backtest_results_main.csv',
                                                       plot_filename='performance_main.png')
    if run_stress_test:
        print("\n" + "=" * 50);
        print("      正在运行压力测试 (常规模式)      ");
        print("=" * 50)
        stress_results_df = run_backtest(start_date=config.STRESS_TEST_START_DATE, end_date=config.STRESS_TEST_END_DATE,
                                         output_filename='backtest_results_stress_test.csv')
        if stress_results_df is not None: run_final_analysis(results_csv_path='backtest_results_stress_test.csv',
                                                             plot_filename='performance_stress_test.png')


def run_optimization_suite():
    print("\n" + "=" * 60);
    print("      ！！！进入 Gamma 参数优化研究模式 ！！！      ");
    print("=" * 60)
    tasks = []
    # ... (收集任务的逻辑无变化) ...
    for name, hypothesis in config.GAMMA_OPTIMIZATION_CONFIGS.items():
        if hypothesis.get('enabled', False):
            param_grid = hypothesis['params'];
            param_names = list(param_grid.keys());
            param_values = list(param_grid.values())
            combinations = list(itertools.product(*param_values))
            for combo in combinations:
                gamma_config = dict(zip(param_names, combo));
                tasks.append({'name': name, 'config': gamma_config})
    if not tasks: print("\n研究模式已启用，但未在config中找到任何 'enabled': True 的假设。"); run_single_backtest_suite(
        run_stress_test=True); return

    print(f"总计将在近期回测周期内，测试 {len(tasks)} 组不同的Gamma参数组合。")
    all_results = []
    temp_config_file = 'temp_gamma_config.json'

    for i, task in enumerate(tasks):
        start_time = time.time()
        gamma_config = task['config']
        print(f"\n--- ({i + 1}/{len(tasks)}) 开始测试假设 '{task['name']}' ---")

        # --- 将gamma配置写入临时文件 ---
        try:
            with open(temp_config_file, 'w') as f:
                json.dump(gamma_config, f)
            print(f"【main.py-发送方】已将配置写入文件: {gamma_config}")
        except Exception as e:
            print(f"[严重错误] 写入临时配置文件失败: {e}");
            continue
        # --- 修复结束 ---

        results_df = run_backtest(
            start_date=config.MAIN_BACKTEST_START_DATE, end_date=config.MAIN_BACKTEST_END_DATE,
            output_filename=None
        )

        if results_df is not None and not results_df.empty:
            metrics = calculate_performance_metrics(results_df['Portfolio_Return'])
            result_record = {'Hypothesis': task['name'], **gamma_config, '年化收益率': metrics[0],
                             '年化波动率': metrics[1], '夏普比率': metrics[2], '索提诺比率': metrics[3],
                             '最大回撤': metrics[5]}
            all_results.append(result_record)
        end_time = time.time()
        print(f"--- 假设 '{task['name']}' 测试完成，耗时: {end_time - start_time:.2f} 秒 ---")

    if os.path.exists(temp_config_file):
        os.remove(temp_config_file)  # 清理临时文件

    if not all_results: print("\n研究模式未能产出任何结果。"); return
    summary_df = pd.DataFrame(all_results);
    summary_df['夏普比率'] = pd.to_numeric(summary_df['夏普比率'], errors='coerce')
    summary_df.sort_values(by='夏普比率', ascending=False, inplace=True);
    output_path = 'gamma_optimization_results.csv'
    summary_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print("\n" + "=" * 60);
    print("      Gamma 参数优化研究完成      ");
    print("=" * 60)
    print(f"所有 {len(all_results)} 组参数的回测结果已汇总至: '{output_path}'")
    print("\n表现最佳的几组参数（按夏普比率排序）:");
    print(summary_df.head().to_string());
    print("=" * 60)


if __name__ == '__main__':
    run_all_downloads();
    run_feature_engineering()
    any_gamma_optimization_enabled = any(
        hypo.get('enabled', False) for hypo in config.GAMMA_OPTIMIZATION_CONFIGS.values())
    if any_gamma_optimization_enabled:
        run_optimization_suite()
    else:
        # 在常规模式前，确保临时文件不存在
        if os.path.exists('temp_gamma_config.json'): os.remove('temp_gamma_config.json')
        run_single_backtest_suite(run_stress_test=True)
    print("\n" + "=" * 50);
    print("      所有流程已成功完成      ");
    print("=" * 50)