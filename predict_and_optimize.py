"""Forecast asset returns and solve the constrained allocation problem."""
from __future__ import annotations

import numpy as np
import cvxpy as cp
import torch

import config
from build_model import TCNReturnModel
from risk_management import get_dynamic_constraints


def predict_with_uncertainty(asset: str, features: np.ndarray, n_features: int) -> tuple[float, float]:
    """Aggregate forecasts from all available seeded model checkpoints."""
    predictions = []
    for seed in config.RANDOM_SEEDS:
        path = config.MODEL_DIR / f"tcn_model_{asset}_seed{seed}.pt"
        if not path.exists():
            continue
        model = TCNReturnModel(**{**config.TCN_PARAMS, "input_size": n_features})
        try:
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        except (RuntimeError, ValueError):
            continue
        model.eval()
        with torch.no_grad():
            predictions.append(model(torch.tensor(features, dtype=torch.float32)).item())
    return (float(np.mean(predictions)), float(np.std(predictions))) if predictions else (0.0, 0.0)


def optimize_portfolio(expected_returns: np.ndarray, uncertainties: np.ndarray, scenario_returns: np.ndarray, asset_names: list[str], current_weights: np.ndarray, latest_macro_features: dict, gamma_override: float | None = None) -> np.ndarray:
    """Maximize forecast and momentum subject to regime-aware long-only bounds."""
    if scenario_returns.ndim == 1:
        scenario_returns = scenario_returns.reshape(-1, 1)
    minimum, maximum, regime = get_dynamic_constraints(latest_macro_features, asset_names, uncertainties)
    gamma = config.GAMMA_BY_REGIME[regime] if gamma_override is None else gamma_override
    momentum_weight = config.MOMENTUM_REGIME_WEIGHTS[regime] if config.ENABLE_DYNAMIC_MOMENTUM else config.MOMENTUM_WEIGHT
    covariance = np.atleast_2d(np.cov(scenario_returns, rowvar=False))
    weights = cp.Variable(len(expected_returns))
    momentum = scenario_returns[-min(config.MOMENTUM_LOOKBACK, len(scenario_returns)):].mean(axis=0)
    variance = cp.quad_form(weights, covariance)
    turnover = cp.norm1(weights - current_weights)
    constraints = [cp.sum(weights) == 1, weights >= minimum, weights <= maximum]
    objective = cp.Maximize(expected_returns @ weights + momentum_weight * (momentum @ weights) - gamma * variance - config.TRANSACTION_COST * turnover)
    problem = cp.Problem(objective, constraints)
    try:
        problem.solve(solver=cp.ECOS, verbose=False)
    except cp.SolverError:
        problem.solve(verbose=False)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or weights.value is None:
        return current_weights
    return np.asarray(weights.value).reshape(-1)


def run_prediction_and_optimization(features: np.ndarray, returns: np.ndarray, current_weights: np.ndarray, latest_macro_features: dict, gamma_override: float | None = None) -> np.ndarray:
    """Forecast every asset and calculate the next allocation."""
    assets = returns.columns.tolist()
    latest = features.tail(config.N_STEPS).to_numpy()[np.newaxis, :, :]
    forecasts = [predict_with_uncertainty(asset, latest, features.shape[1]) for asset in assets]
    return optimize_portfolio(np.array([item[0] for item in forecasts]), np.array([item[1] for item in forecasts]), returns.tail(config.N_STEPS * 3).to_numpy(), assets, current_weights, latest_macro_features, gamma_override)
