"""Command-line entry point for downloading data and running backtests."""

import argparse

import config
from analyze import run_final_analysis
from backtest import run_backtest
from download_robust import run_all_downloads
from feature_engineering import run_feature_engineering


def run_suite(include_stress_test: bool) -> None:
    """Build inputs, run the primary backtest, and optionally run a stress period."""
    run_all_downloads()
    run_feature_engineering()
    main_results = run_backtest(config.MAIN_BACKTEST_START_DATE, config.MAIN_BACKTEST_END_DATE, "backtest_results_main.csv")
    run_final_analysis(main_results, "performance_main.png")
    if include_stress_test:
        stress_results = run_backtest(config.STRESS_TEST_START_DATE, config.STRESS_TEST_END_DATE, "backtest_results_stress_test.csv")
        run_final_analysis(stress_results, "performance_stress_test.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-stress-test", action="store_true", help="Run only the primary backtest period.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_suite(include_stress_test=not args.skip_stress_test)
