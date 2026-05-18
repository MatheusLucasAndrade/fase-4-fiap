from __future__ import annotations

from functools import lru_cache
from http import HTTPStatus

from stock_predictor.infrastructure.monitoring.logging import get_logger

logger = get_logger("Dependencies")

from stock_predictor.application.use_cases.predict_price import PredictPriceUseCase
from stock_predictor.application.use_cases.train_model import TrainModelUseCase
from stock_predictor.config import get_settings
from stock_predictor.domain.entities import TimeSeriesConfig
from stock_predictor.infrastructure.data.yfinance_market_data import (
    YFinanceMarketDataAdapter,
)
from stock_predictor.infrastructure.model.artifact_store import TorchArtifactStore
from stock_predictor.infrastructure.preprocessing.time_series_preprocessor import (
    TimeSeriesPreprocessor,
)


@lru_cache(maxsize=1)
def get_market_data_adapter() -> YFinanceMarketDataAdapter:
    logger.info("adaptador de dados de mercado criado", status=HTTPStatus.OK)
    return YFinanceMarketDataAdapter()


@lru_cache(maxsize=1)
def get_preprocessor() -> TimeSeriesPreprocessor:
    logger.info("preprocessador criado", status=HTTPStatus.OK)
    return TimeSeriesPreprocessor()


@lru_cache(maxsize=1)
def get_artifact_store() -> TorchArtifactStore:
    from stock_predictor.infrastructure.model.artifact_store import TorchArtifactStore

    try:
        from stock_predictor.infrastructure.model.lstm_model import build_lstm_model
    except Exception:

        def build_lstm_model(_model_kwargs):
            raise RuntimeError("Torch model factory unavailable in this environment")

    settings = get_settings()
    logger.info("repositório de artefatos criado", status=HTTPStatus.OK)
    return TorchArtifactStore(
        settings.model_dir,
        build_lstm_model,
        retention_policy=settings.retention_policy,
    )


@lru_cache(maxsize=1)
def get_trainer():

    try:
        from stock_predictor.infrastructure.model.lstm_model import build_lstm_model
        from stock_predictor.infrastructure.model.torch_trainer import TorchLSTMTrainer

        logger.info("usando TorchLSTMTrainer", status=HTTPStatus.OK)
        return TorchLSTMTrainer(build_lstm_model)
    except Exception:
        from stock_predictor.infrastructure.model.simple_trainer import NumpyTrainer

        logger.warning(
            "Torch trainer indisponível, usando NumpyTrainer como fallback",
            status=HTTPStatus.OK,
        )
        return NumpyTrainer()


def get_train_use_case() -> TrainModelUseCase:
    settings = get_settings()
    logger.info("use case de treinamento criado", status=HTTPStatus.OK)
    return TrainModelUseCase(
        market_data_port=get_market_data_adapter(),
        preprocessor=get_preprocessor(),
        trainer=get_trainer(),
        artifact_store=get_artifact_store(),
        plot_dir=settings.model_dir,
    )


def get_predict_use_case() -> PredictPriceUseCase:
    logger.info("use case de previsão criado", status=HTTPStatus.OK)
    return PredictPriceUseCase(
        market_data_port=get_market_data_adapter(),
        preprocessor=get_preprocessor(),
        artifact_store=get_artifact_store(),
    )


def build_training_config(
    ticker: str,
    start_date,
    end_date,
    interval: str,
    lookback: int,
    epochs: int,
    batch_size: int,
    hidden_size: int,
    num_layers: int,
    dropout: float,
    learning_rate: float,
    patience: int,
    weight_decay: float = 0.0001,
    gradient_clip: float = 1.0,
    direction_loss_weight: float = 0.2,
    direction_loss_scale: float = 100.0,
    target_mode: str = "return",
    feature_set: str = "technical",
    model_name: str = "lstm_close_forecaster",
) -> TimeSeriesConfig:
    target_column = "return" if target_mode == "return" else "Close"
    return TimeSeriesConfig(
        ticker=ticker,
        start_date=start_date,
        end_date=end_date,
        interval=interval,
        lookback=lookback,
        epochs=epochs,
        batch_size=batch_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        learning_rate=learning_rate,
        patience=patience,
        weight_decay=weight_decay,
        gradient_clip=gradient_clip,
        direction_loss_weight=direction_loss_weight,
        direction_loss_scale=direction_loss_scale,
        target_mode=target_mode,
        feature_set=feature_set,
        target_column=target_column,
        model_name=model_name,
    )
