"""Train the seeded TCN ensemble for each asset in a walk-forward window."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import config
from build_model import TCNReturnModel

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    """Seed supported pseudo-random generators for a repeatable training run."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_sequences(features: pd.DataFrame, targets: pd.Series, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Align features and targets, then create lagged prediction samples."""
    aligned = features.join(targets, how="inner")
    values, target_values = aligned[features.columns].to_numpy(), aligned[targets.name].to_numpy()
    return np.array([values[i - n_steps:i] for i in range(n_steps, len(aligned))]), np.array([target_values[i] for i in range(n_steps, len(aligned))])


def train_single_model(inputs: np.ndarray, targets: np.ndarray, asset: str, seed: int) -> None:
    """Train and persist the best validation checkpoint for one asset and seed."""
    set_seed(seed)
    split = int(len(inputs) * (1 - config.VALIDATION_SPLIT))
    if split == 0 or split == len(inputs):
        return
    def loader(x, y, shuffle): return DataLoader(TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32).reshape(-1, 1)), batch_size=config.BATCH_SIZE, shuffle=shuffle)
    train_loader, validation_loader = loader(inputs[:split], targets[:split], True), loader(inputs[split:], targets[split:], False)
    params = {**config.TCN_PARAMS, "input_size": inputs.shape[2]}
    model = TCNReturnModel(**params).to(DEVICE)
    optimizer, loss_function, best_loss = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE), nn.MSELoss(), float("inf")
    for _ in range(config.N_EPOCHS):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad(); loss_function(model(x.to(DEVICE)), y.to(DEVICE)).backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = sum(loss_function(model(x.to(DEVICE)), y.to(DEVICE)).item() for x, y in validation_loader) / len(validation_loader)
        if loss < best_loss:
            best_loss = loss; config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), config.MODEL_DIR / f"tcn_model_{asset}_seed{seed}.pt")


def run_training_pipeline(train_features_df: pd.DataFrame, train_returns_df: pd.DataFrame) -> None:
    """Fit an independently seeded ensemble for every investable asset."""
    for asset in train_returns_df:
        inputs, targets = create_sequences(train_features_df, train_returns_df[asset], config.N_STEPS)
        for seed in config.RANDOM_SEEDS:
            if len(inputs): train_single_model(inputs, targets, asset, seed)
