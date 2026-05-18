from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from stock_predictor.domain.entities import PreparedDataset
from stock_predictor.exceptions import InsufficientDataError, ValidationError
from stock_predictor.infrastructure.monitoring.logging import get_logger

logger = get_logger("Preprocessor")


class TimeSeriesPreprocessor:

    def fit_transform(
        self,
        frame: Any,
        lookback: int,
        target_column: str,
        validation_ratio: float,
        test_ratio: float,
        feature_set: str,
        target_mode: str,
    ) -> PreparedDataset:
        logger.info("preprocessador: fit_transform iniciado", status=HTTPStatus.OK)
        cleaned = self._clean_frame(frame)
        base_column = "Close" if "Close" in cleaned.columns else target_column
        if feature_set == "technical" or target_mode == "return":
            cleaned = self._add_technical_features(cleaned, base_column)
        cleaned = cleaned.dropna()
        feature_columns = self._resolve_feature_columns(cleaned, target_column)

        if validation_ratio + test_ratio >= 1.0:
            raise ValidationError(
                "validation_ratio + test_ratio must be lower than 1.0."
            )
        if len(cleaned) <= lookback + 1:
            raise InsufficientDataError(
                f"Not enough rows to create lookback windows. "
                f"Need at least {lookback + 2} rows, got {len(cleaned)}."
            )

        values = cleaned.loc[:, feature_columns].to_numpy(dtype=np.float32)
        train_cut = max(
            lookback + 1, int(len(cleaned) * (1.0 - validation_ratio - test_ratio))
        )
        val_cut = max(train_cut + 1, int(len(cleaned) * (1.0 - test_ratio)))

        scaler = MinMaxScaler()
        scaler.fit(values[:train_cut])
        scaled = scaler.transform(values).astype(np.float32)

        target_index = feature_columns.index(target_column)
        x_train, y_train, x_val, y_val, x_test, y_test = self._build_windows(
            scaled,
            target_index,
            lookback,
            train_cut,
            val_cut,
        )

        logger.info("preprocessador: fit_transform concluído", status=HTTPStatus.OK)

        return PreparedDataset(
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            x_test=x_test,
            y_test=y_test,
            scaler=scaler,
            feature_columns=tuple(feature_columns),
            target_column=target_column,
            lookback=lookback,
        )

    def prepare_inference_window(
        self,
        frame: Any,
        lookback: int,
        scaler: Any,
        feature_columns: tuple[str, ...],
        target_column: str,
    ) -> np.ndarray:
        logger.info(
            "preprocessador: prepare_inference_window iniciado", status=HTTPStatus.OK
        )
        try:
            cleaned = self._clean_frame(frame)
            if any(column not in cleaned.columns for column in feature_columns):
                base_column = "Close" if "Close" in cleaned.columns else target_column
                cleaned = self._add_technical_features(cleaned, base_column)
                cleaned = cleaned.dropna()
            aligned = self._align_for_features(cleaned, feature_columns, target_column)
            if len(aligned) < lookback:
                raise InsufficientDataError(
                    "Not enough rows to build an inference window."
                )

            values = aligned.loc[:, feature_columns].to_numpy(dtype=np.float32)
            scaled = scaler.transform(values).astype(np.float32)
            logger.info(
                "preprocessador: prepare_inference_window concluído",
                status=HTTPStatus.OK,
            )
            return scaled[-lookback:].reshape(1, lookback, len(feature_columns))
        except Exception:
            logger.exception(
                "preprocessador: prepare_inference_window falhou",
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            raise

    def inverse_transform_target(
        self,
        values: Any,
        scaler: Any,
        feature_columns: tuple[str, ...],
        target_column: str,
    ) -> np.ndarray:
        logger.info(
            "preprocessador: inverse_transform_target iniciado", status=HTTPStatus.OK
        )
        try:
            values_array = np.asarray(values, dtype=np.float32).reshape(-1)
            restored = np.zeros(
                (len(values_array), len(feature_columns)), dtype=np.float32
            )
            target_index = feature_columns.index(target_column)
            restored[:, target_index] = values_array
            inverse = scaler.inverse_transform(restored)
            logger.info(
                "preprocessador: inverse_transform_target concluído",
                status=HTTPStatus.OK,
            )
            return inverse[:, target_index]
        except Exception:
            logger.exception(
                "preprocessador: inverse_transform_target falhou",
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            raise

    def prepare_scaled_series(
        self,
        frame: Any,
        scaler: Any,
        feature_columns: tuple[str, ...],
        target_column: str,
    ) -> np.ndarray:
        logger.info(
            "preprocessador: prepare_scaled_series iniciado", status=HTTPStatus.OK
        )
        try:
            cleaned = self._clean_frame(frame)
            if any(column not in cleaned.columns for column in feature_columns):
                base_column = "Close" if "Close" in cleaned.columns else target_column
                cleaned = self._add_technical_features(cleaned, base_column)
                cleaned = cleaned.dropna()
            aligned = self._align_for_features(cleaned, feature_columns, target_column)
            values = aligned.loc[:, feature_columns].to_numpy(dtype=np.float32)
            logger.info(
                "preprocessador: prepare_scaled_series concluído", status=HTTPStatus.OK
            )
            return scaler.transform(values).astype(np.float32)
        except Exception:
            logger.exception(
                "preprocessador: prepare_scaled_series falhou",
                status=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            raise

    def _clean_frame(self, frame: Any) -> pd.DataFrame:
        cleaned = pd.DataFrame(frame).copy()
        if "Date" in cleaned.columns:
            cleaned["Date"] = pd.to_datetime(cleaned["Date"])
            cleaned = cleaned.set_index("Date")
        elif "Datetime" in cleaned.columns:
            cleaned["Datetime"] = pd.to_datetime(cleaned["Datetime"])
            cleaned = cleaned.set_index("Datetime")

        if not isinstance(cleaned.index, pd.DatetimeIndex):
            cleaned = cleaned.reset_index(drop=True)

        cleaned = cleaned.sort_index()
        cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
        numeric_columns = cleaned.select_dtypes(include=["number"]).columns
        cleaned.loc[:, numeric_columns] = (
            cleaned.loc[:, numeric_columns].ffill().bfill()
        )
        cleaned = cleaned.dropna()
        return cleaned

    def _resolve_feature_columns(
        self, frame: pd.DataFrame, target_column: str
    ) -> list[str]:
        preferred = ["Open", "High", "Low", target_column, "Adj Close", "Volume"]
        technical = [
            "return",
            "log_return",
            "ma_5",
            "ma_10",
            "ma_20",
            "vol_5",
            "vol_10",
            "rsi_14",
        ]
        if any(column in frame.columns for column in technical):
            preferred = preferred + technical
        feature_columns: list[str] = []
        seen: set[str] = set()
        for column in preferred:
            if column in seen:
                continue
            if column in frame.columns and pd.api.types.is_numeric_dtype(frame[column]):
                feature_columns.append(column)
                seen.add(column)
        if target_column not in feature_columns:
            if target_column in frame.columns:
                if target_column not in seen:
                    feature_columns.append(target_column)
                    seen.add(target_column)
            else:
                raise ValueError(
                    f"Target column '{target_column}' not found in the input data."
                )

        if len(feature_columns) == 1:
            feature_columns = [target_column]
        return feature_columns

    def _align_for_features(
        self,
        frame: pd.DataFrame,
        feature_columns: tuple[str, ...],
        target_column: str,
    ) -> pd.DataFrame:
        aligned = frame.copy()
        if target_column not in aligned.columns:
            raise ValidationError(
                f"Target column '{target_column}' is required for inference."
            )

        for column in feature_columns:
            if column not in aligned.columns:
                aligned[column] = aligned[target_column]

        return aligned.loc[:, list(feature_columns)]

    def _add_technical_features(
        self, frame: pd.DataFrame, base_column: str
    ) -> pd.DataFrame:
        if base_column not in frame.columns:
            return frame

        enriched = frame.copy()
        close_series = enriched[base_column].astype(float)
        enriched["return"] = close_series.pct_change()
        enriched["log_return"] = np.log(close_series / close_series.shift(1))
        enriched["ma_5"] = close_series.rolling(5).mean()
        enriched["ma_10"] = close_series.rolling(10).mean()
        enriched["ma_20"] = close_series.rolling(20).mean()
        enriched["vol_5"] = close_series.rolling(5).std()
        enriched["vol_10"] = close_series.rolling(10).std()

        delta = close_series.diff()
        gain = delta.clip(lower=0.0)
        loss = (-delta).clip(lower=0.0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs = avg_gain / (avg_loss + 1e-8)
        enriched["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

        return enriched

    def _build_windows(
        self,
        scaled: np.ndarray,
        target_index: int,
        lookback: int,
        train_cut: int,
        val_cut: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        train_x: list[np.ndarray] = []
        train_y: list[float] = []
        val_x: list[np.ndarray] = []
        val_y: list[float] = []
        test_x: list[np.ndarray] = []
        test_y: list[float] = []

        for index in range(lookback, len(scaled)):
            sample_x = scaled[index - lookback : index]
            sample_y = float(scaled[index, target_index])
            if index < train_cut:
                train_x.append(sample_x)
                train_y.append(sample_y)
            elif index < val_cut:
                val_x.append(sample_x)
                val_y.append(sample_y)
            else:
                test_x.append(sample_x)
                test_y.append(sample_y)

        return (
            np.asarray(train_x, dtype=np.float32),
            np.asarray(train_y, dtype=np.float32),
            np.asarray(val_x, dtype=np.float32),
            np.asarray(val_y, dtype=np.float32),
            np.asarray(test_x, dtype=np.float32),
            np.asarray(test_y, dtype=np.float32),
        )
