from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

import torch
from torch import nn

from stock_predictor.infrastructure.monitoring.logging import get_logger

logger = get_logger("LSTMModel")


class LSTMRegressor(nn.Module):

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int,
        dropout: float,
    ) -> None:
        super().__init__()
        effective_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=effective_dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output, _ = self.lstm(inputs)
        last_step = output[:, -1, :]
        dropped = self.dropout(last_step)
        return self.head(dropped)


def build_lstm_model(model_kwargs: dict[str, Any]) -> LSTMRegressor:
    logger.info("construtor LSTM chamado", status=HTTPStatus.OK)
    return LSTMRegressor(
        input_size=int(model_kwargs["input_size"]),
        hidden_size=int(model_kwargs["hidden_size"]),
        num_layers=int(model_kwargs["num_layers"]),
        dropout=float(model_kwargs["dropout"]),
    )
