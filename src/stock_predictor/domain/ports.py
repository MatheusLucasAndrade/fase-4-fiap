from __future__ import annotations

from datetime import date
from typing import Any, Protocol

from stock_predictor.domain.entities import (
    LoadedModelArtifact,
    ModelArtifact,
    PreparedDataset,
    TimeSeriesConfig,
    TrainingReport,
)


class MarketDataPort(Protocol):

    def fetch_history(
        self,
        ticker: str,
        start_date: date | None,
        end_date: date | None,
        interval: str,
    ) -> Any: ...


class TimeSeriesPreprocessorPort(Protocol):

    def fit_transform(
        self,
        frame: Any,
        lookback: int,
        target_column: str,
        validation_ratio: float,
        test_ratio: float,
        feature_set: str,
        target_mode: str,
    ) -> PreparedDataset: ...

    def prepare_inference_window(
        self,
        frame: Any,
        lookback: int,
        scaler: Any,
        feature_columns: tuple[str, ...],
        target_column: str,
    ) -> Any: ...

    def inverse_transform_target(
        self,
        values: Any,
        scaler: Any,
        feature_columns: tuple[str, ...],
        target_column: str,
    ) -> Any: ...

    def prepare_scaled_series(
        self,
        frame: Any,
        scaler: Any,
        feature_columns: tuple[str, ...],
        target_column: str,
    ) -> Any: ...


class ModelTrainerPort(Protocol):

    def train(
        self,
        dataset: PreparedDataset,
        config: TimeSeriesConfig,
        inverse_transform_target: Any,
    ) -> TrainingReport: ...


class ModelArtifactStorePort(Protocol):

    def save(
        self, model: Any, scaler: Any, metadata: dict[str, Any]
    ) -> ModelArtifact: ...

    def load_latest(self, model_name: str) -> LoadedModelArtifact: ...
    def list_artifacts(self, model_name: str) -> list[dict[str, Any]]: ...

    def load_by_stem(self, stem: str) -> LoadedModelArtifact: ...
