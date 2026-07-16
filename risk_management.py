"""Regime-aware portfolio bounds used by the optimizer."""
from __future__ import annotations

import numpy as np
import config


def get_dynamic_constraints(latest_macro_features: dict, asset_names: list[str], uncertainties: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Return long-only portfolio bounds and the detected macro regime."""
    del uncertainties  # Reserved for future uncertainty-aware position limits.
    index = {name: position for position, name in enumerate(asset_names)}
    minimum = np.zeros(len(asset_names))
    maximum = np.full(len(asset_names), config.BASE_MAX_WEIGHT_PER_ASSET)
    vix = latest_macro_features.get("VIX", 20.0)
    cpi_yoy = latest_macro_features.get("CPI_YoY", 0.0)
    cfnai_ma = latest_macro_features.get("CFNAI_MA", 0.0)

    def set_min(asset: str, value: float) -> None:
        if asset in index:
            minimum[index[asset]] = value

    def set_max(asset: str, value: float) -> None:
        if asset in index:
            maximum[index[asset]] = min(maximum[index[asset]], value)

    if vix > config.VIX_CRISIS_LEVEL:
        regime = "crisis"
        set_min("Deposit_ret", 0.30); set_max("VNQ_ret", 0.10); set_max("LQD_ret", 0.10)
    elif cfnai_ma > config.GROWTH_THRESHOLD_CFNAI and cpi_yoy <= config.INFLATION_THRESHOLD_CPI:
        regime = "goldilocks"; set_max("TLT_ret", 0.20)
    elif cfnai_ma > config.GROWTH_THRESHOLD_CFNAI:
        regime = "overheating"; set_min("GLD_ret", 0.10); set_min("TIP_ret", 0.10)
    elif cpi_yoy > config.INFLATION_THRESHOLD_CPI:
        regime = "stagflation"; set_min("Deposit_ret", 0.20); set_max("TLT_ret", 0.15)
    else:
        regime = "recession"; set_min("TLT_ret", 0.20); set_min("GLD_ret", 0.20)
    if config.ENABLE_L2_CREDIT_STRESS_ALERT and latest_macro_features.get("MOVE", 100.0) > config.MOVE_STRESS_LEVEL:
        set_max("VNQ_ret", 0.15); set_max("LQD_ret", 0.15)
    maximum = np.maximum(minimum, maximum)
    if maximum.sum() < 1.0:
        maximum /= maximum.sum()
    return minimum, maximum, regime
