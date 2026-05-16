from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Sequence

from stock_predictor.domain.entities import TimeSeriesConfig


@dataclass(frozen=True)
class TrainModelCommand:

    config: TimeSeriesConfig


@dataclass(frozen=True)
class PredictPriceCommand:

    ticker: str | None = None
    prices: Sequence[float] | None = None
    history: Sequence[dict[str, Any]] | None = None
    start_date: date | None = None
    end_date: date | None = None
    interval: str = "1d"
    lookback: int | None = None
    model_name: str = "lstm_close_forecaster"
