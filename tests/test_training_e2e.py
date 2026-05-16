from __future__ import annotations

import json
import shutil
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from stock_predictor.application.use_cases.train_model import TrainModelUseCase
from stock_predictor.domain.entities import TimeSeriesConfig
from stock_predictor.infrastructure.model.artifact_store import TorchArtifactStore
from stock_predictor.infrastructure.model.simple_trainer import NumpyTrainer
from stock_predictor.infrastructure.preprocessing.time_series_preprocessor import (
    TimeSeriesPreprocessor,
)


class SyntheticMarketData:

    def fetch_history(
        self,
        ticker=None,
        start_date=None,
        end_date=None,
        interval="1d",
    ):
        num_days = 200
        dates = pd.date_range("2020-01-01", periods=num_days, freq="D")
        close_prices = np.linspace(10, 20, num_days) + np.random.normal(
            0, 0.5, num_days
        )

        return pd.DataFrame(
            {
                "Date": dates,
                "Open": close_prices + np.random.normal(0, 0.2, num_days),
                "High": close_prices + np.abs(np.random.normal(0, 0.3, num_days)),
                "Low": close_prices - np.abs(np.random.normal(0, 0.3, num_days)),
                "Close": close_prices,
                "Volume": np.random.uniform(1000, 5000, num_days),
            }
        )


class TrainingEndToEndTests(unittest.TestCase):

    def setUp(self):
        self.test_dir = Path("models_e2e_test")
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    def tearDown(self):
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    def test_full_training_pipeline_produces_artifact(self):
        market = SyntheticMarketData()
        preprocessor = TimeSeriesPreprocessor()
        trainer = NumpyTrainer()
        store = TorchArtifactStore(
            root_dir=self.test_dir,
            model_factory=lambda kw: None,
        )

        use_case = TrainModelUseCase(
            market_data_port=market,
            preprocessor=preprocessor,
            trainer=trainer,
            artifact_store=store,
            plot_dir=self.test_dir,
        )

        config = TimeSeriesConfig(
            ticker="TEST",
            lookback=10,
            epochs=1,
            batch_size=8,
        )

        result = use_case.execute(SimpleNamespace(config=config))

        self.assertIsNotNone(result)
        self.assertIsNotNone(result.artifact)
        self.assertIn("mae", result.metrics)
        self.assertIn("rmse", result.metrics)
        self.assertIn("directional_accuracy", result.metrics)
        self.assertIn("sharpe_simulated", result.metrics)
        self.assertIn("hit_ratio", result.metrics)
        self.assertIn("price_mae", result.metrics)
        self.assertIn("price_rmse", result.metrics)
        self.assertIsNotNone(result.validation_metrics)
        self.assertIn("mae", result.validation_metrics)
        self.assertIn("price_mae", result.validation_metrics)
        self.assertIn("price_mae", result.baseline_metrics)
        self.assertIn("price_mae", result.walk_forward_metrics)

        artifact_path = Path(result.artifact.model_path)
        self.assertTrue(artifact_path.exists(), "Model file was not saved")

        metadata_path = Path(result.artifact.metadata_path)
        self.assertTrue(metadata_path.exists(), "Metadata file was not saved")

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.assertEqual(metadata["model_name"], "lstm_close_forecaster")
        self.assertIn("model_type", metadata)
        self.assertIn("model_path", metadata)
        self.assertIn("scaler_path", metadata)

    def test_artifact_can_be_loaded_after_save(self):
        market = SyntheticMarketData()
        preprocessor = TimeSeriesPreprocessor()
        trainer = NumpyTrainer()
        store = TorchArtifactStore(
            root_dir=self.test_dir,
            model_factory=lambda kw: None,
        )

        use_case = TrainModelUseCase(
            market_data_port=market,
            preprocessor=preprocessor,
            trainer=trainer,
            artifact_store=store,
            plot_dir=self.test_dir,
        )

        config = TimeSeriesConfig(
            ticker="TEST",
            lookback=10,
            epochs=1,
            batch_size=8,
        )

        use_case.execute(SimpleNamespace(config=config))

        loaded = store.load_latest("lstm_close_forecaster")
        self.assertIsNotNone(loaded)
        self.assertIsNotNone(loaded.model)
        self.assertIsNotNone(loaded.scaler)
        self.assertIsNotNone(loaded.metadata)

    def test_retention_policy_during_training(self):
        market = SyntheticMarketData()
        preprocessor = TimeSeriesPreprocessor()
        trainer = NumpyTrainer()
        store = TorchArtifactStore(
            root_dir=self.test_dir,
            model_factory=lambda kw: None,
            retention_policy=3,
        )

        use_case = TrainModelUseCase(
            market_data_port=market,
            preprocessor=preprocessor,
            trainer=trainer,
            artifact_store=store,
            plot_dir=self.test_dir,
        )

        config = TimeSeriesConfig(
            ticker="TEST",
            lookback=10,
            epochs=1,
            batch_size=8,
        )

        for _ in range(5):
            use_case.execute(SimpleNamespace(config=config))

        artifacts = store.list_artifacts("lstm_close_forecaster")
        self.assertEqual(
            len(artifacts), 3, "Retention policy not enforced during training"
        )

    def test_training_with_different_lookback_values(self):
        market = SyntheticMarketData()
        preprocessor = TimeSeriesPreprocessor()
        trainer = NumpyTrainer()
        store = TorchArtifactStore(
            root_dir=self.test_dir,
            model_factory=lambda kw: None,
        )

        use_case = TrainModelUseCase(
            market_data_port=market,
            preprocessor=preprocessor,
            trainer=trainer,
            artifact_store=store,
            plot_dir=self.test_dir,
        )

        lookback_values = [5, 10, 20]
        for lookback in lookback_values:
            config = TimeSeriesConfig(
                ticker="TEST",
                lookback=lookback,
                epochs=1,
                batch_size=8,
            )
            result = use_case.execute(SimpleNamespace(config=config))
            self.assertIsNotNone(result.metrics["mae"])

    def test_metrics_are_valid_numbers(self):
        market = SyntheticMarketData()
        preprocessor = TimeSeriesPreprocessor()
        trainer = NumpyTrainer()
        store = TorchArtifactStore(
            root_dir=self.test_dir,
            model_factory=lambda kw: None,
        )

        use_case = TrainModelUseCase(
            market_data_port=market,
            preprocessor=preprocessor,
            trainer=trainer,
            artifact_store=store,
            plot_dir=self.test_dir,
        )

        config = TimeSeriesConfig(
            ticker="TEST",
            lookback=10,
            epochs=1,
            batch_size=8,
        )

        result = use_case.execute(SimpleNamespace(config=config))

        for metric_name, metric_value in result.metrics.items():
            self.assertIsInstance(
                metric_value, (int, float), f"Metric {metric_name} is not numeric"
            )
            self.assertTrue(
                np.isfinite(metric_value), f"Metric {metric_name} is not finite"
            )


if __name__ == "__main__":
    unittest.main()
