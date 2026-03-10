# risk_management.py
import numpy as np
import config


def get_dynamic_constraints(
        latest_macro_features: dict,
        asset_names: list,
        uncertainties: np.ndarray
) -> tuple[np.ndarray, np.ndarray, str]:
    """
    执行“危机 -> 四象限”主导判断，并根据开关决定是否叠加独立的二级预警。
    """
    n_assets = len(asset_names)
    asset_map = {name: i for i, name in enumerate(asset_names)}

    min_weights = np.zeros(n_assets)
    max_weights = np.full(n_assets, config.BASE_MAX_WEIGHT_PER_ASSET)

    vix = latest_macro_features.get('VIX', 20)
    cpi_yoy = latest_macro_features.get('CPI_YoY', 0)
    cfnai_ma = latest_macro_features.get('CFNAI_MA', 0)

    # 1. 宏观状态主导层判断
    if vix > config.VIX_CRISIS_LEVEL:
        regime = "crisis"
        print(f"    >>>>> 市场状态识别: {regime.upper()} (VIX={vix:.2f}) <<<<<")
        if 'Deposit_ret' in asset_map: min_weights[asset_map['Deposit_ret']] = 0.30
        if 'GLD_ret' in asset_map: max_weights[asset_map['GLD_ret']] = 0.50
        if 'TLT_ret' in asset_map: max_weights[asset_map['TLT_ret']] = 0.50
        if 'VNQ_ret' in asset_map: max_weights[asset_map['VNQ_ret']] = 0.10
        if 'LQD_ret' in asset_map: max_weights[asset_map['LQD_ret']] = 0.10

    else:
        is_growth_positive = cfnai_ma > config.GROWTH_THRESHOLD_CFNAI
        is_inflation_high = cpi_yoy > config.INFLATION_THRESHOLD_CPI

        if is_growth_positive and not is_inflation_high:
            regime = "goldilocks"
            print(f"    >>>>> 市场状态识别: {regime.upper()} (CFNAI_MA={cfnai_ma:.2f}, CPI={cpi_yoy:.2f}%) <<<<<")
            if 'TLT_ret' in asset_map: max_weights[asset_map['TLT_ret']] = 0.20

        elif is_growth_positive and is_inflation_high:
            regime = "overheating"
            print(f"    >>>>> 市场状态识别: {regime.upper()} (CFNAI_MA={cfnai_ma:.2f}, CPI={cpi_yoy:.2f}%) <<<<<")
            if 'GLD_ret' in asset_map: min_weights[asset_map['GLD_ret']] = 0.10
            if 'TIP_ret' in asset_map: min_weights[asset_map['TIP_ret']] = 0.10

        elif not is_growth_positive and is_inflation_high:
            regime = "stagflation"
            print(f"    >>>>> 市场状态识别: {regime.upper()} (CFNAI_MA={cfnai_ma:.2f}, CPI={cpi_yoy:.2f}%) <<<<<")
            if 'Deposit_ret' in asset_map: min_weights[asset_map['Deposit_ret']] = 0.20
            if 'TLT_ret' in asset_map: max_weights[asset_map['TLT_ret']] = 0.15

        else:
            regime = "recession"
            print(f"    >>>>> 市场状态识别: {regime.upper()} (CFNAI_MA={cfnai_ma:.2f}, CPI={cpi_yoy:.2f}%) <<<<<")
            if 'TLT_ret' in asset_map: min_weights[asset_map['TLT_ret']] = 0.20
            if 'GLD_ret' in asset_map: min_weights[asset_map['GLD_ret']] = 0.20

    # --- 最终升级：将二级预警放入可开关的“提示框”内 ---
    # 2. 独立风险预警层 (信贷压力检查)
    # 只有当开关为True时，此模块才会生效
    if config.ENABLE_L2_CREDIT_STRESS_ALERT:
        move_index = latest_macro_features.get('MOVE', 100)
        if move_index > config.MOVE_STRESS_LEVEL:
            print(f"    >>>>> 独立预警 (L2): [信贷压力] MOVE指数 ({move_index:.2f}) 偏高，对相关资产施加额外限制。 <<<<<")
            if 'VNQ_ret' in asset_map:
                max_weights[asset_map['VNQ_ret']] = min(max_weights[asset_map['VNQ_ret']], 0.15)
            if 'LQD_ret' in asset_map:
                max_weights[asset_map['LQD_ret']] = min(max_weights[asset_map['LQD_ret']], 0.15)


    # 最终的约束整合与安全检查
    max_weights = np.maximum(min_weights, max_weights)
    if np.sum(max_weights) < 1.0:
        max_weights = max_weights / np.sum(max_weights)

    return min_weights, max_weights, regime