from __future__ import annotations

import unittest
from datetime import date

from stock_predictor.domain.entities import TimeSeriesConfig
from stock_predictor.interfaces.api.schemas import (
    HealthResponse,
    PredictRequest,
    TrainRequest,
)


class ConfigValidationTests(unittest.TestCase):

    def test_valid_config_creation(self):
        config = TimeSeriesConfig(
            ticker="PETR4.SA",
            lookback=60,
            epochs=10,
            batch_size=32,
        )
        self.assertEqual(config.ticker, "PETR4.SA")
        self.assertEqual(config.lookback, 60)

    def test_config_with_dates(self):
        start = date(2023, 1, 1)
        end = date(2024, 1, 1)
        config = TimeSeriesConfig(
            ticker="TEST",
            start_date=start,
            end_date=end,
            lookback=10,
            epochs=1,
            batch_size=8,
        )
        self.assertEqual(config.start_date, start)
        self.assertEqual(config.end_date, end)

    def test_lookback_minimum(self):
        config = TimeSeriesConfig(ticker="TEST", lookback=1, epochs=1, batch_size=8)
        self.assertEqual(config.lookback, 1)

    def test_epochs_minimum(self):
        config = TimeSeriesConfig(ticker="TEST", lookback=10, epochs=1, batch_size=8)
        self.assertEqual(config.epochs, 1)

    def test_batch_size_minimum(self):
        config = TimeSeriesConfig(ticker="TEST", lookback=10, epochs=1, batch_size=1)
        self.assertEqual(config.batch_size, 1)

    def test_validation_ratio_range(self):
        config = TimeSeriesConfig(
            ticker="TEST",
            validation_ratio=0.2,
            test_ratio=0.1,
            lookback=10,
            epochs=1,
            batch_size=8,
        )
        self.assertEqual(config.validation_ratio, 0.2)
        self.assertEqual(config.test_ratio, 0.1)

    def test_model_name_is_set(self):
        config = TimeSeriesConfig(ticker="TEST", lookback=10, epochs=1, batch_size=8)
        self.assertEqual(config.model_name, "lstm_close_forecaster")


class TrainRequestValidationTests(unittest.TestCase):

    def test_predict_request_validation(self):

        request = PredictRequest(
            ticker="PETR4.SA",
            start_date=None,
            end_date=None,
        )
        self.assertEqual(request.ticker, "PETR4.SA")

    def test_predict_request_accepts_history(self):

        request = PredictRequest(
            history=[
                {
                    "date": "2026-05-01",
                    "open": 30.0,
                    "high": 31.0,
                    "low": 29.5,
                    "close": 30.5,
                    "volume": 1000,
                }
            ],
            lookback=1,
        )
        self.assertEqual(request.history[0].close, 30.5)

    def test_train_request_validation(self):

        request = TrainRequest(
            ticker="PETR4.SA",
            lookback=60,
            epochs=10,
            batch_size=32,
        )
        self.assertEqual(request.ticker, "PETR4.SA")
        self.assertEqual(request.lookback, 60)

    def test_health_response_has_status(self):

        response = HealthResponse(status="healthy")
        self.assertEqual(response.status, "healthy")


if __name__ == "__main__":
    unittest.main()
