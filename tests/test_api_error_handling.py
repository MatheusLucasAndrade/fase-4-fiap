from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import numpy as np
from fastapi.testclient import TestClient

from stock_predictor.application.use_cases.predict_price import PredictPriceUseCase
from stock_predictor.domain.entities import LoadedModelArtifact
from stock_predictor.exceptions import (
    DataFetchError,
    InsufficientDataError,
    ValidationError,
)
from stock_predictor.interfaces.api.app import create_app
from stock_predictor.interfaces.api.dependencies import (
    get_predict_use_case,
)


class APIErrorHandlingIntegrationTests(unittest.TestCase):

    def setUp(self):
        self.app = create_app()
        self.client = TestClient(self.app)

    def _mock_artifact_store(self):
        mock_store = MagicMock()
        mock_model = MagicMock()
        mock_scaler = MagicMock()
        mock_scaler.transform.return_value = [[1.0] * 60]
        mock_scaler.inverse_transform.return_value = [[100.0]]
        mock_model.predict.return_value = [[0.5]]
        mock_model.eval.return_value = None

        mock_model.return_value = MagicMock()
        mock_model.return_value.cpu.return_value.numpy.return_value = np.array([[0.5]])

        mock_store.load_latest.return_value = LoadedModelArtifact(
            model=mock_model,
            scaler=mock_scaler,
            metadata={
                "model_type": "test",
                "metrics": {},
                "feature_columns": ["Close"],
                "target_column": "Close",
                "lookback": 60,
            },
        )
        return mock_store

    def test_invalid_ticker_returns_400(self):

        def mock_predict_use_case():

            mock_adapter = MagicMock()
            mock_adapter.fetch_history.side_effect = ValidationError(
                "Ticker must be a non-empty string"
            )
            mock_preprocessor = MagicMock()
            mock_artifact_store = self._mock_artifact_store()
            return PredictPriceUseCase(
                market_data_port=mock_adapter,
                preprocessor=mock_preprocessor,
                artifact_store=mock_artifact_store,
            )

        self.app.dependency_overrides[get_predict_use_case] = mock_predict_use_case

        response = self.client.post(
            "/predict",
            json={
                "ticker": "",
                "lookback": 60,
                "interval": "1d",
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("error_code", response.json())

    def test_data_fetch_error_returns_503(self):

        def mock_predict_use_case():
            mock_adapter = MagicMock()
            mock_adapter.fetch_history.side_effect = DataFetchError(
                "Service unavailable"
            )
            mock_preprocessor = MagicMock()
            mock_artifact_store = self._mock_artifact_store()
            return PredictPriceUseCase(
                market_data_port=mock_adapter,
                preprocessor=mock_preprocessor,
                artifact_store=mock_artifact_store,
            )

        self.app.dependency_overrides[get_predict_use_case] = mock_predict_use_case

        response = self.client.post(
            "/predict",
            json={
                "ticker": "NONEXISTENT",
                "lookback": 60,
                "interval": "1d",
            },
        )
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error_code"], "DATA_FETCH_ERROR")

    def test_insufficient_data_returns_422(self):

        def mock_predict_use_case():
            mock_adapter = MagicMock()
            mock_preprocessor = MagicMock()
            mock_preprocessor.prepare_inference_window.side_effect = (
                InsufficientDataError("Not enough data rows")
            )
            mock_artifact_store = self._mock_artifact_store()
            return PredictPriceUseCase(
                market_data_port=mock_adapter,
                preprocessor=mock_preprocessor,
                artifact_store=mock_artifact_store,
            )

        self.app.dependency_overrides[get_predict_use_case] = mock_predict_use_case

        response = self.client.post(
            "/predict",
            json={
                "ticker": "TEST",
                "lookback": 100,
                "interval": "1d",
            },
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["error_code"], "INSUFFICIENT_DATA")

    def test_health_endpoint_always_works(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_missing_required_fields_returns_422(self):
        response = self.client.post(
            "/predict",
            json={
                "lookback": 60,
            },
        )
        self.assertEqual(response.status_code, 422)

    def tearDown(self):
        self.app.dependency_overrides.clear()


class APIResponseSchemaTests(unittest.TestCase):

    def setUp(self):
        self.app = create_app()
        self.client = TestClient(self.app)

    def test_error_response_includes_error_code(self):
        response = self.client.post(
            "/predict",
            json={
                "ticker": "",
                "lookback": 60,
            },
        )
        self.assertIn("error_code", response.json())

    def test_error_response_includes_message(self):
        response = self.client.post(
            "/predict",
            json={
                "ticker": "",
                "lookback": 60,
            },
        )
        self.assertIn("message", response.json())

    def test_error_response_includes_error_field(self):
        response = self.client.post(
            "/predict",
            json={
                "ticker": "",
                "lookback": 60,
            },
        )
        self.assertIn("error", response.json())


if __name__ == "__main__":
    unittest.main()
