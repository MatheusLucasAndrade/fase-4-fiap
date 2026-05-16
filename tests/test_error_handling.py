from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from stock_predictor.exceptions import (
    DataFetchError,
    InsufficientDataError,
    ModelNotFoundError,
    PreprocessingError,
    StockPredictorError,
    TrainingError,
    ValidationError,
)
from stock_predictor.infrastructure.data.yfinance_market_data import (
    YFinanceMarketDataAdapter,
)
from stock_predictor.infrastructure.preprocessing.time_series_preprocessor import (
    TimeSeriesPreprocessor,
)


class ExceptionTests(unittest.TestCase):

    def test_stock_predictor_error_base(self):
        exc = StockPredictorError("Test error")
        self.assertEqual(exc.message, "Test error")
        self.assertEqual(exc.error_code, "INTERNAL_ERROR")

    def test_data_fetch_error(self):
        exc = DataFetchError("Connection failed")
        self.assertEqual(exc.message, "Connection failed")
        self.assertEqual(exc.error_code, "DATA_FETCH_ERROR")

    def test_validation_error(self):
        exc = ValidationError("Invalid input")
        self.assertEqual(exc.message, "Invalid input")
        self.assertEqual(exc.error_code, "VALIDATION_ERROR")

    def test_insufficient_data_error(self):
        exc = InsufficientDataError("Not enough data")
        self.assertEqual(exc.message, "Not enough data")
        self.assertEqual(exc.error_code, "INSUFFICIENT_DATA")

    def test_model_not_found_error(self):
        exc = ModelNotFoundError("my_model")
        self.assertIn("my_model", exc.message)
        self.assertEqual(exc.error_code, "MODEL_NOT_FOUND")

    def test_training_error(self):
        exc = TrainingError("Training failed")
        self.assertEqual(exc.message, "Training failed")
        self.assertEqual(exc.error_code, "TRAINING_ERROR")

    def test_preprocessing_error(self):
        exc = PreprocessingError("Preprocessing failed")
        self.assertEqual(exc.message, "Preprocessing failed")
        self.assertEqual(exc.error_code, "PREPROCESSING_ERROR")

    def test_exception_is_subclass_of_exception(self):
        exc = ValidationError("test")
        self.assertIsInstance(exc, Exception)


class APIErrorHandlingTests(unittest.TestCase):

    def test_invalid_ticker_raises_validation_error(self):

        adapter = YFinanceMarketDataAdapter()

        with self.assertRaises(ValidationError):
            adapter.fetch_history("", None, None, "1d")

    def test_insufficient_lookback_raises_error(self):

        preprocessor = TimeSeriesPreprocessor()
        df = pd.DataFrame(
            {
                "Close": np.linspace(10, 20, 5),
                "Open": np.linspace(9.5, 19.5, 5),
                "High": np.linspace(10.5, 20.5, 5),
                "Low": np.linspace(9, 19, 5),
                "Volume": np.linspace(1000, 5000, 5),
            }
        )

        with self.assertRaises(InsufficientDataError):
            preprocessor.fit_transform(
                df,
                lookback=10,
                target_column="Close",
                validation_ratio=0.2,
                test_ratio=0.1,
                feature_set="technical",
                target_mode="price",
            )

    def test_invalid_ratios_raise_validation_error(self):
        preprocessor = TimeSeriesPreprocessor()
        df = pd.DataFrame(
            {
                "Close": np.linspace(10, 20, 100),
                "Open": np.linspace(9.5, 19.5, 100),
                "High": np.linspace(10.5, 20.5, 100),
                "Low": np.linspace(9, 19, 100),
                "Volume": np.linspace(1000, 5000, 100),
            }
        )

        with self.assertRaises(ValidationError):
            preprocessor.fit_transform(
                df,
                lookback=10,
                target_column="Close",
                validation_ratio=0.6,
                test_ratio=0.5,
                feature_set="technical",
                target_mode="price",
            )


if __name__ == "__main__":
    unittest.main()
