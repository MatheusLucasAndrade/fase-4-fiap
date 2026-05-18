from __future__ import annotations

from datetime import datetime, timezone
from http import HTTPStatus
from pathlib import Path
from typing import Any

import numpy as np

from stock_predictor.application.dto import TrainModelCommand
from stock_predictor.domain.entities import TrainModelResult
from stock_predictor.domain.metrics import (
    compute_forecast_metrics,
    compute_return_price_metrics,
    empty_metrics,
)
from stock_predictor.domain.ports import (
    MarketDataPort,
    ModelArtifactStorePort,
    ModelTrainerPort,
    TimeSeriesPreprocessorPort,
)
from stock_predictor.infrastructure.monitoring.logging import get_logger
from stock_predictor.infrastructure.visualization import plot_predictions

logger = get_logger("TrainUseCase")


class TrainModelUseCase:

    def __init__(
        self,
        market_data_port: MarketDataPort,
        preprocessor: TimeSeriesPreprocessorPort,
        trainer: ModelTrainerPort,
        artifact_store: ModelArtifactStorePort,
        plot_dir: Path,
    ) -> None:
        self._market_data_port = market_data_port
        self._preprocessor = preprocessor
        self._trainer = trainer
        self._artifact_store = artifact_store
        self._plot_dir = plot_dir

    def execute(self, command: TrainModelCommand) -> TrainModelResult:
        logger.info("execução de treinamento iniciada", status=HTTPStatus.OK)
        history = self._market_data_port.fetch_history(
            ticker=command.config.ticker,
            start_date=command.config.start_date,
            end_date=command.config.end_date,
            interval=command.config.interval,
        )
        dataset = self._preprocessor.fit_transform(
            frame=history,
            lookback=command.config.lookback,
            target_column=command.config.target_column,
            validation_ratio=command.config.validation_ratio,
            test_ratio=command.config.test_ratio,
            feature_set=command.config.feature_set,
            target_mode=command.config.target_mode,
        )
        report = self._trainer.train(
            dataset, command.config, self._preprocessor.inverse_transform_target
        )

        validation_metrics = self._compute_validation_metrics(
            dataset, report.model, command.config
        )
        baseline_metrics = self._compute_baseline_metrics(dataset, command.config)
        walk_forward_metrics = self._compute_walk_forward_metrics(
            history, dataset, report.model, command.config
        )

        metadata = {
            "model_name": command.config.model_name,
            "ticker": command.config.ticker,
            "start_date": (
                command.config.start_date.isoformat()
                if command.config.start_date
                else None
            ),
            "end_date": (
                command.config.end_date.isoformat() if command.config.end_date else None
            ),
            "interval": command.config.interval,
            "lookback": command.config.lookback,
            "epochs": command.config.epochs,
            "batch_size": command.config.batch_size,
            "learning_rate": command.config.learning_rate,
            "weight_decay": command.config.weight_decay,
            "gradient_clip": command.config.gradient_clip,
            "direction_loss_weight": command.config.direction_loss_weight,
            "direction_loss_scale": command.config.direction_loss_scale,
            "feature_columns": list(dataset.feature_columns),
            "target_column": dataset.target_column,
            "model_kwargs": report.model_kwargs,
            "metrics": report.metrics,
            "validation_metrics": validation_metrics,
            "baseline_metrics": baseline_metrics,
            "walk_forward_metrics": walk_forward_metrics,
            "target_mode": command.config.target_mode,
            "feature_set": command.config.feature_set,
            "history": report.history,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        artifact = self._artifact_store.save(report.model, dataset.scaler, metadata)

        plot_path = self._plot_dir / f"{command.config.model_name}_predictions.png"
        plot_predictions(report.target_values, report.predicted_values, plot_path)

        logger.info("treinamento concluído", status=HTTPStatus.OK)

        return TrainModelResult(
            artifact=artifact,
            metrics=report.metrics,
            history=report.history,
            plot_path=str(plot_path),
            validation_metrics=validation_metrics,
            baseline_metrics=baseline_metrics,
            walk_forward_metrics=walk_forward_metrics,
        )

    def _compute_validation_metrics(
        self, dataset: Any, model: Any, config: Any
    ) -> dict[str, float]:
        if dataset.x_val.size == 0:
            return empty_metrics(config.target_mode)

        predictions_scaled = self._predict_scaled(model, dataset.x_val)
        predicted_values = self._preprocessor.inverse_transform_target(
            predictions_scaled,
            dataset.scaler,
            dataset.feature_columns,
            dataset.target_column,
        )
        target_values = self._preprocessor.inverse_transform_target(
            dataset.y_val.reshape(-1, 1),
            dataset.scaler,
            dataset.feature_columns,
            dataset.target_column,
        )
        return self._compute_metrics(
            target_values,
            predicted_values,
            target_mode=config.target_mode,
            previous_prices=self._previous_prices(dataset.x_val, dataset),
        )

    def _compute_baseline_metrics(self, dataset: Any, config: Any) -> dict[str, float]:
        if dataset.x_test.size == 0:
            return empty_metrics(config.target_mode)

        target_index = dataset.feature_columns.index(dataset.target_column)
        baseline_scaled = dataset.x_test[:, -1, target_index].reshape(-1, 1)
        predicted_values = self._preprocessor.inverse_transform_target(
            baseline_scaled,
            dataset.scaler,
            dataset.feature_columns,
            dataset.target_column,
        )
        target_values = self._preprocessor.inverse_transform_target(
            dataset.y_test.reshape(-1, 1),
            dataset.scaler,
            dataset.feature_columns,
            dataset.target_column,
        )
        return self._compute_metrics(
            target_values,
            predicted_values,
            target_mode=config.target_mode,
            previous_prices=self._previous_prices(dataset.x_test, dataset),
        )

    def _compute_walk_forward_metrics(
        self,
        history: Any,
        dataset: Any,
        model: Any,
        config: Any,
    ) -> dict[str, float]:
        scaled_series = self._preprocessor.prepare_scaled_series(
            history,
            dataset.scaler,
            dataset.feature_columns,
            dataset.target_column,
        )
        if len(scaled_series) <= dataset.lookback:
            return empty_metrics(config.target_mode)

        total_len = len(scaled_series)
        train_cut = max(
            dataset.lookback + 1,
            int(total_len * (1.0 - config.validation_ratio - config.test_ratio)),
        )
        start_index = max(train_cut, dataset.lookback)
        if start_index >= total_len:
            return empty_metrics(config.target_mode)

        windows = [
            scaled_series[i - dataset.lookback : i]
            for i in range(start_index, total_len)
        ]
        features = np.asarray(windows, dtype=np.float32)
        target_index = dataset.feature_columns.index(dataset.target_column)
        targets_scaled = scaled_series[start_index:total_len, target_index].reshape(
            -1, 1
        )

        predictions_scaled = self._predict_scaled(model, features)
        predicted_values = self._preprocessor.inverse_transform_target(
            predictions_scaled,
            dataset.scaler,
            dataset.feature_columns,
            dataset.target_column,
        )
        target_values = self._preprocessor.inverse_transform_target(
            targets_scaled,
            dataset.scaler,
            dataset.feature_columns,
            dataset.target_column,
        )
        return self._compute_metrics(
            target_values,
            predicted_values,
            target_mode=config.target_mode,
            previous_prices=self._previous_prices(features, dataset),
        )

    def _predict_scaled(self, model: Any, features: np.ndarray) -> np.ndarray:
        if features.size == 0:
            return np.empty((0, 1), dtype=np.float32)

        try:
            import torch
        except Exception:
            torch = None

        if torch is not None and hasattr(model, "eval"):
            model.eval()
            with torch.no_grad():
                outputs = model(torch.tensor(features, dtype=torch.float32))
                if hasattr(outputs, "cpu"):
                    return outputs.cpu().numpy().reshape(-1, 1)
                return np.asarray(outputs).reshape(-1, 1)

        try:
            return np.array(model.predict(features)).reshape(-1, 1)
        except Exception:
            return np.array(model(features)).reshape(-1, 1)

    def _compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_mode: str,
        previous_prices: np.ndarray | None = None,
    ) -> dict[str, float]:
        metrics = compute_forecast_metrics(y_true, y_pred, target_mode=target_mode)
        if target_mode == "return" and previous_prices is not None:
            metrics.update(
                compute_return_price_metrics(previous_prices, y_true, y_pred)
            )
        return metrics

    def _previous_prices(self, features: np.ndarray, dataset: Any) -> np.ndarray:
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
