from __future__ import annotations

from datetime import datetime, timezone
from time import perf_counter
from typing import Sequence

import numpy as np
import pandas as pd

try:
    import torch
except Exception:
    torch = None

from http import HTTPStatus

from stock_predictor.application.dto import PredictPriceCommand
from stock_predictor.domain.entities import PredictionResult
from stock_predictor.domain.ports import (
    MarketDataPort,
    ModelArtifactStorePort,
    TimeSeriesPreprocessorPort,
)
from stock_predictor.infrastructure.monitoring.logging import get_logger

logger = get_logger("PredictUseCase")


class PredictPriceUseCase:

    def __init__(
        self,
        market_data_port: MarketDataPort,
        preprocessor: TimeSeriesPreprocessorPort,
        artifact_store: ModelArtifactStorePort,
    ) -> None:
        self._market_data_port = market_data_port
        self._preprocessor = preprocessor
        self._artifact_store = artifact_store

    def execute(self, command: PredictPriceCommand) -> PredictionResult:
        start = perf_counter()
        logger.info("execução de previsão iniciada", status=HTTPStatus.OK)
        artifact = self._artifact_store.load_latest(command.model_name)
        lookback = command.lookback or int(artifact.metadata["lookback"])
        target_mode = str(artifact.metadata.get("target_mode", "price"))

        if command.history is not None:
            frame = self._history_to_frame(command.history)
            source = "history"
            last_close = float(frame["Close"].iloc[-1])
        elif command.prices is not None:
            frame = pd.DataFrame({"Close": list(command.prices)})
            source = "series"
            last_close = float(command.prices[-1])
        else:
            ticker = command.ticker or str(artifact.metadata.get("ticker", "PETR4.SA"))
            frame = self._market_data_port.fetch_history(
                ticker=ticker,
                start_date=command.start_date,
                end_date=command.end_date,
                interval=command.interval,
            )
            source = ticker
            last_close = float(frame["Close"].iloc[-1])

        window = self._preprocessor.prepare_inference_window(
            frame=frame,
            lookback=lookback,
            scaler=artifact.scaler,
            feature_columns=tuple(artifact.metadata["feature_columns"]),
            target_column=str(artifact.metadata["target_column"]),
        )

        model = artifact.model

        if torch is not None and hasattr(model, "eval"):
            model.eval()
            with torch.no_grad():
                out = model(torch.tensor(window, dtype=torch.float32))
                if hasattr(out, "cpu"):
                    arr = out.cpu().numpy()
                else:
                    arr = np.array(out)
                raw_prediction = arr.reshape(-1, 1)
        else:

            try:
                raw_prediction = np.array(model.predict(window)).reshape(-1, 1)
            except Exception:
                result = model(window)
                raw_prediction = np.array(result).reshape(-1, 1)

        predicted_values = self._preprocessor.inverse_transform_target(
            raw_prediction,
            artifact.scaler,
            tuple(artifact.metadata["feature_columns"]),
            str(artifact.metadata["target_column"]),
        )

        predicted_return: float | None = None
        if (
            target_mode == "return"
            or str(artifact.metadata.get("target_column")) == "return"
        ):
            predicted_return = float(predicted_values[0])
            predicted_value = float(last_close * (1.0 + predicted_return))
        else:
            predicted_value = float(predicted_values[0])
        latency_ms = (perf_counter() - start) * 1000.0

        logger.info("previsão concluída", status=HTTPStatus.OK)

        return PredictionResult(
            predicted_close=predicted_value,
            predicted_return=predicted_return,
            model_name=command.model_name,
            source=source,
            lookback=lookback,
            latency_ms=latency_ms,
            generated_at=datetime.now(timezone.utc),
        )

    def _history_to_frame(self, history: Sequence[dict]) -> pd.DataFrame:
        rows = []
        for row in history:
            close = row["close"]
            rows.append(
                {
                    "Date": row.get("date"),
                    "Open": close if row.get("open") is None else row["open"],
                    "High": close if row.get("high") is None else row["high"],
                    "Low": close if row.get("low") is None else row["low"],
                    "Close": close,
                    "Adj Close": (
                        close if row.get("adj_close") is None else row["adj_close"]
                    ),
                    "Volume": 0.0 if row.get("volume") is None else row["volume"],
                }
            )
        return pd.DataFrame(rows)
