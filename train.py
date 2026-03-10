# train.py
import os
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import pandas as pd
from typing import Tuple
import random
import config

from build_model import MyTCNModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_sequences(features: pd.DataFrame, targets: pd.Series, n_steps: int) -> Tuple[np.ndarray, np.ndarray]:
    # ... (此函数无变化)
    X, y = [], []
    aligned_df = features.join(targets, how='inner')
    feature_values = aligned_df[features.columns].values
    target_values = aligned_df[targets.name].values
    for i in range(n_steps, len(aligned_df)):
        X.append(feature_values[i - n_steps:i])
        y.append(target_values[i])
    return np.array(X), np.array(y)


def _train_single_model(X: np.ndarray, y: np.ndarray, asset_name: str, n_features: int, seed: int):
    set_seed(seed)  # 使用传入的特定种子

    print(f"    -> 正在为资产 [{asset_name}] 训练模型 (种子: {seed})...")
    # ... (后续训练逻辑无变化)
    split_index = int(len(X) * (1 - config.VALIDATION_SPLIT))
    X_train, X_val = X[:split_index], X[split_index:]
    y_train, y_val = y[:split_index], y[split_index:]
    if len(X_train) == 0 or len(X_val) == 0: return
    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                             torch.tensor(y_train, dtype=torch.float32).view(-1, 1))
    val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                           torch.tensor(y_val, dtype=torch.float32).view(-1, 1))
    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)
    model_params = config.TCN_PARAMS.copy()
    model_params["input_size"] = n_features
    model = MyTCNModel(**model_params).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    best_val_loss = float('inf')
    for epoch in range(config.N_EPOCHS):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                total_val_loss += loss.item()
        avg_val_loss = total_val_loss / len(val_loader) if val_loader else float('inf')
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            if not os.path.exists(config.MODEL_SAVE_DIR): os.makedirs(config.MODEL_SAVE_DIR)
            # --- 保存模型时，文件名包含种子信息 ---
            torch.save(model.state_dict(), os.path.join(config.MODEL_SAVE_DIR, f'tcn_model_{asset_name}_seed{seed}.pt'))
    print(f"    -> [{asset_name}] (种子: {seed}) 训练完成。")


def run_training_pipeline(train_features_df: pd.DataFrame, train_returns_df: pd.DataFrame):
    print("--- 开始动态再训练流程 (模型集成模式) ---")
    n_features = train_features_df.shape[1]
    for asset in train_returns_df.columns:
        print(f"  -> 正在为资产 [{asset}] 构建专家委员会...")
        X_asset, y_asset = create_sequences(train_features_df, train_returns_df[asset], config.N_STEPS)
        if len(X_asset) > 0:
            # --- 循环遍历所有种子，为每个资产训练多个模型 ---
            for seed in config.RANDOM_SEEDS:
                _train_single_model(X_asset, y_asset, asset, n_features, seed)

        else:
            print(f"  -> 警告: 数据不足，无法为 {asset} 创建任何训练样本。")
    print("--- 动态再训练流程完成！ ---")