# predict_and_optimize.py
import os
import torch
import numpy as np
import pandas as pd
import cvxpy as cp
import random
import json
import config

from build_model import MyTCNModel
from risk_management import get_dynamic_constraints


def predict_with_uncertainty(asset_name: str, latest_features: np.ndarray, n_features: int) -> tuple[float, float]:
    # ... (此函数无变化) ...
    ensemble_predictions = []
    for seed in config.RANDOM_SEEDS:
        model_path = os.path.join(config.MODEL_SAVE_DIR, f'tcn_model_{asset_name}_seed{seed}.pt')
        if not os.path.exists(model_path): continue
        model_params = config.TCN_PARAMS.copy();
        model_params["input_size"] = n_features;
        model = MyTCNModel(**model_params)
        try:
            model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        except Exception:
            continue
        model.eval()
        with torch.no_grad():
            input_tensor = torch.tensor(latest_features, dtype=torch.float32);
            pred = model(input_tensor).item()
            ensemble_predictions.append(pred)
    if not ensemble_predictions: return 0.0, 0.0
    return np.mean(ensemble_predictions), np.std(ensemble_predictions)


def optimize_portfolio(
        expected_returns: np.ndarray, uncertainties: np.ndarray, scenario_returns: np.ndarray,
        asset_names: list, current_weights: np.ndarray, latest_macro_features: dict
) -> np.ndarray:
    # --- 终极修复：从临时文件直接读取gamma配置 ---
    gamma_config = None
    temp_config_file = 'temp_gamma_config.json'
    if os.path.exists(temp_config_file):
        try:
            with open(temp_config_file, 'r') as f:
                gamma_config = json.load(f)
            print(f"【optimize_portfolio-接收方】从文件读取的 gamma_config: {gamma_config}")
        except Exception as e:
            print(f"[错误] 读取临时配置文件失败: {e}")
    # --- 修复结束 ---

    n_assets = len(expected_returns)
    if n_assets == 1: return np.array([1.0])
    if scenario_returns.ndim == 1: scenario_returns = scenario_returns.reshape(--1, 1)
    cov_matrix = np.cov(scenario_returns, rowvar=False)

    min_weights, max_weights, regime = get_dynamic_constraints(
        latest_macro_features, asset_names, uncertainties
    )

    regime_to_gamma_key = {
        "goldilocks": "GAMMA_GOLDILOCKS", "overheating": "GAMMA_OVERHEATING",
        "stagflation": "GAMMA_STAGFLATION", "recession": "GAMMA_RECESSION", "crisis": "GAMMA_CRISIS"
    }
    gamma_key = regime_to_gamma_key.get(regime)

    if gamma_config and gamma_key in gamma_config:
        gamma = gamma_config[gamma_key]
    elif gamma_key:
        gamma = getattr(config, gamma_key, 0.5)
    else:
        gamma = config.GAMMA_GOLDILOCKS

    print(f"    -> 采用风险厌恶系数 (gamma={gamma})。")

    if config.ENABLE_DYNAMIC_MOMENTUM:
        momentum_weight = config.MOMENTUM_REGIME_WEIGHTS.get(regime, config.MOMENTUM_WEIGHT)
        print(f"    -> 采用动态动量权重 (weight={momentum_weight:.2f})。")
    else:
        momentum_weight = config.MOMENTUM_WEIGHT

    w = cp.Variable(n_assets, name="weights")
    lookback_period = min(config.MOMENTUM_LOOKBACK, len(scenario_returns))
    momentum_score = np.mean(scenario_returns[-lookback_period:], axis=0)
    portfolio_return = expected_returns @ w
    portfolio_momentum = momentum_score @ w
    portfolio_variance = cp.quad_form(w, cov_matrix)
    turnover = cp.norm1(w - current_weights)
    transaction_cost_penalty = config.TRANSACTION_COST * turnover
    objective = cp.Maximize(
        portfolio_return + momentum_weight * portfolio_momentum - gamma * portfolio_variance - transaction_cost_penalty)
    constraints = [cp.sum(w) == 1, w >= min_weights, w <= max_weights]
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.ECOS, verbose=False)

    if problem.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        # ... (B计划逻辑无变化) ...
        print(f"    -> 警告: 主优化方案失败 (状态: {problem.status})。启动“B计划”...");
        objective_fallback = cp.Minimize(portfolio_variance + transaction_cost_penalty)
        problem_fallback = cp.Problem(objective_fallback, constraints)
        problem_fallback.solve(solver=cp.ECOS, verbose=False)
        if problem_fallback.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            return problem_fallback.solution.primal_vars[w.id]
        else:
            return current_weights
    return w.value


def run_prediction_and_optimization(
        features_for_prediction_df: pd.DataFrame, returns_for_scenario_df: pd.DataFrame,
        current_weights: np.ndarray, latest_macro_features: dict
) -> np.ndarray:
    # ... (此函数签名已移除gamma_config) ...
    all_assets = returns_for_scenario_df.columns.tolist()
    n_features = features_for_prediction_df.shape[1]
    latest_features_np = features_for_prediction_df.tail(config.N_STEPS).values
    latest_features_reshaped = latest_features_np[np.newaxis, :, :]
    expected_returns_list, uncertainties_list = [], []
    for asset in all_assets:
        mean_pred, std_pred = predict_with_uncertainty(asset, latest_features_reshaped, n_features)
        expected_returns_list.append(mean_pred);
        uncertainties_list.append(std_pred)
    mu_vector = np.array(expected_returns_list);
    sigma_vector = np.array(uncertainties_list)
    scenario_matrix = returns_for_scenario_df.tail(config.N_STEPS * 3).values
    optimal_weights = optimize_portfolio(
        expected_returns=mu_vector, uncertainties=sigma_vector, scenario_returns=scenario_matrix,
        asset_names=all_assets, current_weights=current_weights,
        latest_macro_features=latest_macro_features
    )
    return optimal_weights