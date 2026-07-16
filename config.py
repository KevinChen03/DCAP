"""Central configuration for the Conservative Asset Portfolio project."""

from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "artifacts" / "models"
RESULTS_DIR = BASE_DIR / "artifacts" / "results"

DATA_START_DATE = datetime(2004, 1, 1)
DATA_END_DATE = datetime.now()

ASSET_TICKERS = ["GLD", "TIP", "VNQ", "LQD", "TLT"]
BENCHMARK_TICKERS = ["SPY", "AGG"]
MARKET_TICKERS = ["^VIX", "^MOVE", "DBC"]
MACRO_SERIES_IDS = {
    "TB3MS": "3M_TBill", "DFF": "Fed_Funds", "CPIAUCSL": "CPI_Index",
    "UNRATE": "Unemployment", "T10Y2Y": "Yield_Curve", "DGS2": "DGS2",
    "DRSFRMACBS": "Delinquency_Rate", "BAMLH0A0HYM2": "High_Yield_Spread",
    "T10YIE": "Breakeven_Inflation", "CFNAI": "CFNAI",
}

MAIN_BACKTEST_START_DATE = "2021-03-01"
MAIN_BACKTEST_END_DATE = "2024-09-30"
STRESS_TEST_START_DATE = "2007-01-01"
STRESS_TEST_END_DATE = "2010-12-31"
TRAIN_MONTHS = 24
TEST_MONTHS = 6

N_STEPS = 12
N_EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
TCN_PARAMS = {"input_size": -1, "output_size": 1, "num_channels": [32] * 4, "kernel_size": 3, "dropout": 0.2}
RANDOM_SEEDS = [42, 123, 2024, 101, 7]

MAX_ANNUAL_VOL = 0.20
CVAR_BETA = 0.95
CVAR_MAX_LOSS = 0.08
TRANSACTION_COST = 0.0005
BASE_MAX_WEIGHT_PER_ASSET = 0.50
VIX_CRISIS_LEVEL = 35.0
MOVE_STRESS_LEVEL = 120.0
GROWTH_THRESHOLD_CFNAI = 0.0
INFLATION_THRESHOLD_CPI = 3.5
INFLATION_FED_FUNDS_LOOKBACK = 3
GROWTH_INDICATOR_SMOOTHING = 3

GAMMA_BY_REGIME = {"goldilocks": 0.1, "overheating": 0.3, "stagflation": 0.7, "recession": 0.6, "crisis": 0.9}
MOMENTUM_WEIGHT = 0.2
MOMENTUM_LOOKBACK = 3
MOMENTUM_REGIME_WEIGHTS = {"goldilocks": 0.3, "overheating": 0.2, "stagflation": 0.1, "recession": 0.1, "crisis": 0.0}
ENABLE_L2_CREDIT_STRESS_ALERT = True
ENABLE_DYNAMIC_MOMENTUM = True
