from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

import numpy as np


@dataclass(frozen=True)
class TimeSeriesConfig:

    ticker: str = "PETR4.SA"
    start_date: date | None = None
    end_date: date | None = None
    interval: str = "1d"
    lookback: int = 30
    validation_ratio: float = 0.2
    test_ratio: float = 0.1
    epochs: int = 25
    batch_size: int = 32
    learning_rate: float = 0.001
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    patience: int = 10
    weight_decay: float = 0.0001
    gradient_clip: float = 1.0
    direction_loss_weight: float = 0.2
    direction_loss_scale: float = 100.0
    target_mode: str = "return"
    feature_set: str = "technical"
    target_column: str = "return"
    model_name: str = "lstm_close_forecaster"
    random_seed: int = 42


@dataclass
class PreparedDataset:

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    scaler: Any
    feature_columns: tuple[str, ...]
    target_column: str
    lookback: int


@dataclass(frozen=True)
class TrainingReport:

    model: Any
    model_kwargs: dict[str, Any]
    history: list[dict[str, float]]
    metrics: dict[str, float]
    predicted_values: list[float]
    target_values: list[float]


@dataclass(frozen=True)
class ModelArtifact:

    model_path: str
    scaler_path: str
    metadata_path: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LoadedModelArtifact:

    model: Any
    scaler: Any
    metadata: dict[str, Any]


@dataclass(frozen=True)
class TrainModelResult:

    artifact: ModelArtifact
    metrics: dict[str, float]
    history: list[dict[str, float]]
    plot_path: str
    validation_metrics: dict[str, float] | None = None
    baseline_metrics: dict[str, float] | None = None
    walk_forward_metrics: dict[str, float] | None = None


@dataclass(frozen=True)
class PredictionResult:

    predicted_close: float
    model_name: str
    source: str
    lookback: int
    latency_ms: float
    generated_at: datetime
    predicted_return: float | None = None
