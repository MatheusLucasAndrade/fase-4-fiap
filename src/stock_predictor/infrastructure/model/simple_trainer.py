from __future__ import annotations

from http import HTTPStatus
from typing import Any

import numpy as np

from stock_predictor.domain.entities import (
    PreparedDataset,
    TimeSeriesConfig,
    TrainingReport,
)
from stock_predictor.domain.metrics import (
    compute_forecast_metrics,
    compute_return_price_metrics,
)
from stock_predictor.infrastructure.monitoring.logging import get_logger

logger = get_logger("SimpleTrainer")


class MeanPredictor:

    def __init__(self, mean_value: float) -> None:
        self.mean_value = float(mean_value)

    def predict(self, window: np.ndarray) -> np.ndarray:

        batch = window.shape[0]
        return np.full((batch, 1), self.mean_value, dtype=np.float32)


class NumpyTrainer:

    def train(
        self,
        dataset: PreparedDataset,
        config: TimeSeriesConfig,
        inverse_transform_target: Any,
    ) -> TrainingReport:
        logger.info("treinamento do SimpleTrainer iniciado", status=HTTPStatus.OK)

        if dataset.y_train.size == 0:
            mean_scaled = 0.0
        else:
            mean_scaled = float(np.mean(dataset.y_train))

        model = MeanPredictor(mean_scaled)

        preds_scaled = np.full((len(dataset.y_test), 1), mean_scaled, dtype=np.float32)

        predicted_values = inverse_transform_target(
            preds_scaled, dataset.scaler, dataset.feature_columns, dataset.target_column
        )
        target_values = inverse_transform_target(
            dataset.y_test.reshape(-1, 1),
            dataset.scaler,
            dataset.feature_columns,
            dataset.target_column,
        )

        metrics = compute_forecast_metrics(
            target_values,
            predicted_values,
            target_mode=config.target_mode,
        )
        if config.target_mode == "return":
            previous_prices = self._previous_prices(dataset.x_test, dataset)
            metrics.update(
                compute_return_price_metrics(
                    previous_prices, target_values, predicted_values
                )
            )

        history = [{"epoch": 1.0, "train_loss": 0.0, "val_loss": 0.0}]

        logger.info("treinamento do SimpleTrainer concluído", status=HTTPStatus.OK)

        return TrainingReport(
            model=model,
            model_kwargs={
                "input_size": len(dataset.feature_columns),
                "trainer": "numpy_mean",
            },
            history=history,
            metrics=metrics,
            predicted_values=[float(x) for x in predicted_values.reshape(-1)],
            target_values=[float(x) for x in target_values.reshape(-1)],
        )

    def _previous_prices(
        self, features: np.ndarray, dataset: PreparedDataset
    ) -> np.ndarray:
        if features.size == 0:
            return np.empty((0,), dtype=np.float32)
        price_column = "Close" if "Close" in dataset.feature_columns else "Adj Close"
        if price_column not in dataset.feature_columns:
            return np.empty((0,), dtype=np.float32)
        price_index = dataset.feature_columns.index(price_column)
        scaled_prices = features[:, -1, price_index]
        return (scaled_prices - float(dataset.scaler.min_[price_index])) / float(
            dataset.scaler.scale_[price_index]
        )
