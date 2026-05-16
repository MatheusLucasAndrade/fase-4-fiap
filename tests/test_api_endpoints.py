from __future__ import annotations

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace

from fastapi.testclient import TestClient

from stock_predictor.application.dto import PredictPriceCommand, TrainModelCommand
from stock_predictor.domain.entities import PredictionResult
from stock_predictor.interfaces.api.app import create_app
from stock_predictor.interfaces.api.dependencies import (
    get_artifact_store,
    get_predict_use_case,
    get_train_use_case,
)


class FakePredictUseCase:
    def __init__(self):
        self.last_command = None

    def execute(self, command: PredictPriceCommand) -> PredictionResult:
        self.last_command = command
        return PredictionResult(
            predicted_close=123.45,
            model_name="lstm_close_forecaster",
            source="test",
            lookback=5,
            latency_ms=1.23,
            generated_at=datetime.now(timezone.utc),
        )


class FakeTrainUseCase:
    def __init__(self):
        self.last_config = None

    def execute(self, command: TrainModelCommand):
        self.last_config = command.config
        return SimpleNamespace(
            artifact=SimpleNamespace(
                metadata={"model_name": command.config.model_name}
            ),
            metrics={"mae": 0.1},
            validation_metrics={"mae": 0.12},
            baseline_metrics={"mae": 0.2},
            walk_forward_metrics={"mae": 0.15},
            plot_path=None,
        )


class FakeArtifactStore:
    def list_artifacts(self, model_name: str):
        return [
            {
                "model_name": model_name,
                "model_path": "/models/lstm_close_forecaster_20250101T000000Z.pt",
                "trained_at": "2025-01-01T00:00:00Z",
            }
        ]

    def load_by_stem(self, stem: str):
        return SimpleNamespace(metadata={"stem": stem})


class ApiEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self.app = create_app("INFO")
        self.fake_predict = FakePredictUseCase()
        self.fake_train = FakeTrainUseCase()

        self.app.dependency_overrides[get_predict_use_case] = lambda: self.fake_predict
        self.app.dependency_overrides[get_train_use_case] = lambda: self.fake_train
        self.app.dependency_overrides[get_artifact_store] = lambda: FakeArtifactStore()
        self.client = TestClient(self.app)

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"status": "ok"})

    def test_predict(self):
        r = self.client.post(
            "/predict", json={"prices": [1, 2, 3, 4, 5], "lookback": 5}
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("predicted_close", body)

    def test_predict_accepts_ohlcv_history(self):
        r = self.client.post(
            "/predict",
            json={
                "history": [
                    {
                        "date": "2026-05-01",
                        "open": 30.0,
                        "high": 31.0,
                        "low": 29.5,
                        "close": 30.5,
                        "adj_close": 30.5,
                        "volume": 1000,
                    }
                ],
                "lookback": 1,
            },
        )
        self.assertEqual(r.status_code, 200)
        self.assertIsNotNone(self.fake_predict.last_command.history)

    def test_train(self):
        r = self.client.post(
            "/train",
            json={
                "ticker": "PETR4.SA",
                "epochs": 1,
                "lookback": 5,
                "model_name": "custom_lstm",
                "weight_decay": 0.0002,
                "direction_loss_weight": 0.3,
            },
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("model_name", body)
        self.assertEqual(body["model_name"], "custom_lstm")
        self.assertEqual(self.fake_train.last_config.model_name, "custom_lstm")
        self.assertEqual(self.fake_train.last_config.weight_decay, 0.0002)
        self.assertEqual(self.fake_train.last_config.direction_loss_weight, 0.3)

    def test_artifacts(self):
        r = self.client.get("/artifacts/lstm_close_forecaster")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIsInstance(body, list)

    def test_metrics(self):
        r = self.client.get("/metrics")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("process", body)
        self.assertIn("requests", body)


if __name__ == "__main__":
    unittest.main()
