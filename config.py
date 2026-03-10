# config.py
import os
from datetime import datetime

# --- 1. 目录配置 ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_DATA_DIR = os.path.join(BASE_DIR, 'csv_data')
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_SAVE_DIR = os.path.join(BASE_DIR, 'models')

# --- 2. 数据获取配置 ---
DATA_START_DATE = datetime(2004, 1, 1)
DATA_END_DATE = datetime.now()

# 资产 tickers
ASSET_TICKERS = ['GLD', 'TIP', 'VNQ', 'LQD', 'TLT']
# 基准 tickers
BENCHMARK_TICKERS = ['SPY', 'AGG']
# --- 已修改：移除了不可靠的 GC=F 和 HG=F ---
MARKET_TICKERS = ['^VIX', '^MOVE', 'DBC']

# FRED 宏观经济序列ID
MACRO_SERIES_IDS = {
    'TB3MS': '3M_TBill', 'DFF': 'Fed_Funds', 'CPIAUCSL': 'CPI_Index',
    'UNRATE': 'Unemployment', 'T10Y2Y': 'Yield_Curve', 'DGS2': 'DGS2',
    'DRSFRMACBS': 'Delinquency_Rate', 'BAMLH0A0HYM2': 'High_Yield_Spread',
    'T10YIE': 'Breakeven_Inflation', 'CFNAI': 'CFNAI'
}
# --- 已删除：不再需要手动文件配置 ---

# --- 3. 回测配置 ---
MAIN_BACKTEST_START_DATE = "2021-03-01"
MAIN_BACKTEST_END_DATE = "2024-09-30"
STRESS_TEST_START_DATE = "2007-01-01"
STRESS_TEST_END_DATE = "2010-12-31"
TRAIN_MONTHS = 24
TEST_MONTHS = 6

# --- 4. 模型超参数 ---
N_STEPS = 12
N_EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2
TCN_PARAMS = {
    "input_size": -1,
    "output_size": 1,
    "num_channels": [32] * 4,
    "kernel_size": 3,
    "dropout": 0.2
}
N_PREDICTIONS = 100

# --- 5. 优化与风险参数 ---
MAX_ANNUAL_VOL = 0.20
CVAR_BETA = 0.95
CVAR_MAX_LOSS = 0.08
TRANSACTION_COST = 0.0005

# --- 6. 动态风险管理阈值 ---
BASE_MAX_WEIGHT_PER_ASSET = 0.50
UNCERTAINTY_SENSITIVITY = 30.0
VIX_CRISIS_LEVEL = 35.0
YIELD_CURVE_INVERTED_LEVEL = 0.0
MOVE_STRESS_LEVEL = 120.0

# --- 7. 四象限动态风险厌恶系数 ---
GAMMA_GOLDILOCKS = 0.1      # 增长+, 通胀- (最积极)
GAMMA_OVERHEATING = 0.3     # 增长+, 通胀+ (谨慎乐观)
GAMMA_STAGFLATION = 0.7     # 增长-, 通胀+ (高度防御，主防通胀)
GAMMA_RECESSION = 0.6       # 增长-, 通胀- (高度防御，主防衰退)
GAMMA_CRISIS = 0.9          # VIX恐慌 (最高级别防御)

# --- 定义四象限的判断阈值 ---
GROWTH_THRESHOLD_CFNAI = 0.0
INFLATION_THRESHOLD_CPI = 3.5 # CPI年率 > 3.5% 代表通胀压力较大
INFLATION_FED_FUNDS_LOOKBACK = 3    # 判断利率趋势时，回看的月数
GROWTH_INDICATOR_SMOOTHING = 3    # 使用3个月移动平均来平滑增长指标

# --- 8. 动量因子配置 ---
MOMENTUM_WEIGHT = 0.2  # 动量信号在优化目标中的权重，0.2表示给予20%的额外加成
MOMENTUM_LOOKBACK = 3  # 计算动量时回看的月数（例如，过去3个月的平均收益）

# --- 动态动量权重 ---
MOMENTUM_REGIME_WEIGHTS = {
    "goldilocks": 0.3,
    "overheating": 0.2,
    "stagflation": 0.1,
    "recession": 0.1,
    "crisis": 0.0 # 危机中完全不看动量，只看避险
}

# --- 9. 可复现性与模型集成配置 ---
# 使用一组种子来训练多个模型，形成一个“专家委员会”
RANDOM_SEEDS = [42, 123, 2024, 101, 7] # 委员会由5个不同初始模型组成

# --- 10.实验性功能开关 ---
#  开关二级预警系统，以进行对比测试
ENABLE_L2_CREDIT_STRESS_ALERT = True

# 开关：是否启用动态动量因子
ENABLE_DYNAMIC_MOMENTUM = True

# ---11.Gamma参数优化“策略实验室” ---

GAMMA_OPTIMIZATION_CONFIGS = {

    'Hypothesis_01_Standard': {
        'enabled': False,
        'params': {
            'GAMMA_GOLDILOCKS': [0.1],
            'GAMMA_OVERHEATING': [0.3],
            'GAMMA_STAGFLATION': [0.7],
            'GAMMA_RECESSION': [0.6],
            'GAMMA_CRISIS': [0.9]
        }
    },

    'Hypothesis_02_More_Aggressive': {
        'enabled': False,
        'params': {
            'GAMMA_GOLDILOCKS': [0.05],  # 在牛市更激进
            'GAMMA_OVERHEATING': [0.25],
            'GAMMA_STAGFLATION': [0.6],  # 在滞胀中稍稍降低防御
            'GAMMA_RECESSION': [0.5],
            'GAMMA_CRISIS': [0.8]
        }
    },

    'Hypothesis_03_Grid_Search_Test': {
        'enabled': False,
        'params': {
            # 这里可以定义一个真正的网格搜索
            'GAMMA_GOLDILOCKS': [0.1, 0.15],
            'GAMMA_OVERHEATING': [0.3, 0.35],
            'GAMMA_STAGFLATION': [0.7],
            'GAMMA_RECESSION': [0.6],
            'GAMMA_CRISIS': [0.9]
        }
    }
}