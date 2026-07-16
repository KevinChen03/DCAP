"""Temporal convolutional network used for one-step asset-return forecasts."""
from __future__ import annotations

import torch
import torch.nn as nn
from pytorch_tcn.tcn import TCN


class TCNReturnModel(nn.Module):
    """Map a sequence of features to a single next-period return forecast."""

    def __init__(self, input_size: int, output_size: int, num_channels: list[int], kernel_size: int, dropout: float):
        super().__init__()
        self.tcn = TCN(num_inputs=input_size, num_channels=num_channels, kernel_size=kernel_size, dropout=dropout)
        self.linear = nn.Linear(num_channels[-1], output_size)
        nn.init.normal_(self.linear.weight, mean=0.0, std=0.01)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Accept ``(batch, steps, features)`` and return ``(batch, output_size)``."""
        encoded = self.tcn(inputs.permute(0, 2, 1))
        return self.linear(encoded[:, :, -1])
