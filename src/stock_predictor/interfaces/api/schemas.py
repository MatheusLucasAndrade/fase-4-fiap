from __future__ import annotations

from datetime import date, datetime
from typing import Annotated

from pydantic import BaseModel, Field, model_validator


class PriceHistoryRow(BaseModel):
    trade_date: date | None = Field(default=None, alias="date")
    open: float | None = None
    high: float | None = None
    low: float | None = None
    close: float
    adj_close: float | None = None
    volume: float | None = None


class PredictRequest(BaseModel):
    ticker: str | None = Field(default=None, examples=["PETR4.SA"])
    prices: list[float] | None = Field(
        default=None, description="Historical closing prices"
    )
    history: list[PriceHistoryRow] | None = Field(
        default=None, description="Historical OHLCV rows for inference"
    )
    start_date: date | None = None
    end_date: date | None = None
    interval: str = "1d"
    lookback: int | None = Field(default=None, ge=1)
    model_name: str = "lstm_close_forecaster"

    @model_validator(mode="after")
    def validate_source(self) -> "PredictRequest":
        if self.ticker is None and not self.prices and not self.history:
            raise ValueError("Provide either 'ticker', 'prices', or 'history'.")
        return self


class PredictResponse(BaseModel):
    predicted_close: float
    predicted_return: float | None = None
    model_name: str
    source: str
    lookback: int
    latency_ms: float
    generated_at: datetime


class HealthResponse(BaseModel):
    status: str = "ok"


class ReadyResponse(BaseModel):
    status: str
    model_name: str
    artifacts: int


class TrainRequest(BaseModel):
    ticker: str = Field(default="PETR4.SA")
    start_date: date | None = date(2025, 1, 1)
    end_date: date | None = None
    interval: str = "1d"
    lookback: int = Field(default=30, ge=1)
    epochs: int = Field(default=25, ge=1)
    batch_size: int = Field(default=32, ge=1)
    hidden_size: int = Field(default=64, ge=1)
    num_layers: int = Field(default=2, ge=1)
    dropout: float = Field(default=0.2, ge=0.0)
    learning_rate: float = Field(default=0.001, gt=0.0)
    patience: int = Field(default=10, ge=1)
    weight_decay: float = Field(default=0.0001, ge=0.0)
    gradient_clip: float = Field(default=1.0, gt=0.0)
    direction_loss_weight: float = Field(default=0.2, ge=0.0)
    direction_loss_scale: float = Field(default=100.0, gt=0.0)
    target_mode: str = Field(default="return")
    feature_set: str = Field(default="technical")
    model_name: str = Field(default="lstm_close_forecaster")


class TrainResponse(BaseModel):
    model_name: str
    artifact: dict
    metrics: dict
    plot_path: str | None = None
    validation_metrics: dict | None = None
    baseline_metrics: dict | None = None
    walk_forward_metrics: dict | None = None


class ArtifactSummary(BaseModel):
    stem: str
    model_name: str
    trained_at: str | None = None


class ArtifactDetail(BaseModel):
    stem: str
    metadata: dict
