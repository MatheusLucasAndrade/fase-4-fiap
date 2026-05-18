from __future__ import annotations

from http import HTTPStatus
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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

logger = get_logger("TorchTrainer")


class TorchLSTMTrainer:

    def __init__(self, model_factory: Callable[[dict[str, Any]], nn.Module]) -> None:
        self._model_factory = model_factory

    def train(
        self,
        dataset: PreparedDataset,
        config: TimeSeriesConfig,
        inverse_transform_target: Any,
    ) -> TrainingReport:
        logger.info("treinamento do TorchTrainer iniciado", status=HTTPStatus.OK)
        try:
            self._set_seed(config.random_seed)
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model_kwargs = {
                "input_size": len(dataset.feature_columns),
                "hidden_size": config.hidden_size,
                "num_layers": config.num_layers,
                "dropout": config.dropout,
            }
            model = self._model_factory(model_kwargs).to(device)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.learning_rate,
                weight_decay=config.weight_decay,
            )
            criterion = self._build_loss(dataset, config, device)

            train_loader = self._build_loader(
                dataset.x_train, dataset.y_train, config.batch_size, shuffle=True
            )
            val_loader = self._build_loader(
                dataset.x_val, dataset.y_val, config.batch_size, shuffle=False
            )

            history: list[dict[str, float]] = []
            best_state: dict[str, Any] | None = None
            best_val_loss = float("inf")
            patience_counter = 0

            for epoch in range(config.epochs):
                train_loss = self._run_epoch(
                    model,
                    train_loader,
                    criterion,
                    optimizer,
                    device,
                    train=True,
                    gradient_clip=config.gradient_clip,
                )
                val_loss = self._run_epoch(
                    model,
                    val_loader,
                    criterion,
                    optimizer,
                    device,
                    train=False,
                    gradient_clip=config.gradient_clip,
                )
                history.append(
                    {
                        "epoch": float(epoch + 1),
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                    }
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= config.patience:
                    break

                if best_state is not None:
                    model.load_state_dict(best_state)

            test_predictions_scaled = self._predict(model, dataset.x_test, device)
            target_values_scaled = dataset.y_test.reshape(-1, 1)

            predicted_values = inverse_transform_target(
                test_predictions_scaled,
                dataset.scaler,
                dataset.feature_columns,
                dataset.target_column,
            )
            target_values = inverse_transform_target(
                target_values_scaled,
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
            model = model.to("cpu")

            logger.info("treinamento do TorchTrainer concluído", status=HTTPStatus.OK)

            return TrainingReport(
                model=model,
                model_kwargs=model_kwargs,
                history=history,
                metrics=metrics,
                predicted_values=[
                    float(value) for value in predicted_values.reshape(-1)
                ],
                target_values=[float(value) for value in target_values.reshape(-1)],
            )
        except Exception as exc:  # pragma: no cover - surface via logs
            logger.exception(
                f"treinamento do TorchTrainer falhou: {exc}",
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            raise

    def _build_loader(
        self, features: np.ndarray, targets: np.ndarray, batch_size: int, shuffle: bool
    ) -> DataLoader:
        tensor_features = torch.tensor(features, dtype=torch.float32)
        tensor_targets = torch.tensor(targets, dtype=torch.float32).view(-1, 1)
        dataset = TensorDataset(tensor_features, tensor_targets)
        return DataLoader(
            dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False
        )

    def _run_epoch(
        self,
        model: nn.Module,
        loader: DataLoader,
        criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        train: bool,
        gradient_clip: float,
    ) -> float:
        if len(loader.dataset) == 0:
            return 0.0

        model.train(mode=train)
        total_loss = 0.0
        for batch_features, batch_targets in loader:
            batch_features = batch_features.to(device)
            batch_targets = batch_targets.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(batch_features)
            loss = criterion(outputs, batch_targets)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=gradient_clip
                )
                optimizer.step()
            total_loss += float(loss.item()) * len(batch_features)
        return total_loss / len(loader.dataset)

    def _build_loss(
        self, dataset: PreparedDataset, config: TimeSeriesConfig, device: torch.device
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        target_index = dataset.feature_columns.index(dataset.target_column)
        target_scale = float(dataset.scaler.scale_[target_index])
        target_min = float(dataset.scaler.min_[target_index])
        target_scale_tensor = torch.tensor(target_scale, dtype=torch.float32).to(device)
        target_min_tensor = torch.tensor(target_min, dtype=torch.float32).to(device)

        def inverse_scaled_target(values: torch.Tensor) -> torch.Tensor:
            return (values - target_min_tensor) / target_scale_tensor

        def loss(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            regression_loss = F.smooth_l1_loss(outputs, targets)
            if config.target_mode != "return" or config.direction_loss_weight <= 0.0:
                return regression_loss

            raw_outputs = inverse_scaled_target(outputs)
            raw_targets = inverse_scaled_target(targets)
            direction_targets = (raw_targets > 0.0).float()
            direction_logits = raw_outputs * config.direction_loss_scale
            direction_loss = F.binary_cross_entropy_with_logits(
                direction_logits,
                direction_targets,
            )
            return regression_loss + config.direction_loss_weight * direction_loss

        return loss

    def _set_seed(self, seed: int) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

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

    def _predict(
        self, model: nn.Module, features: np.ndarray, device: torch.device
    ) -> np.ndarray:
        if len(features) == 0:
            return np.empty((0, 1), dtype=np.float32)
        model.eval()
        with torch.no_grad():
            tensor_features = torch.tensor(features, dtype=torch.float32).to(device)
            predictions = model(tensor_features).cpu().numpy()
        return predictions.reshape(-1, 1)
