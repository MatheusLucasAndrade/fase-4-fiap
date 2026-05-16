from __future__ import annotations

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


class FakeMarketData:
    def fetch_history(
        self,
        ticker=None,
        start_date=None,
        end_date=None,
        interval="1d",
    ):
        df = pd.DataFrame(
            {
                "Date": pd.date_range("2020-01-01", periods=100, freq="D"),
                "Open": np.linspace(10, 20, 100),
                "High": np.linspace(10.5, 20.5, 100),
                "Low": np.linspace(9.5, 19.5, 100),
                "Close": np.linspace(10.2, 20.2, 100),
                "Volume": np.linspace(1000, 5000, 100),
            }
        )
        return df


class TrainingIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path("models_test")
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    def tearDown(self):
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    def test_small_train_run(self):
        market = FakeMarketData()
        preprocessor = TimeSeriesPreprocessor()
        trainer = NumpyTrainer()
        store = TorchArtifactStore(
            root_dir=self.test_dir,
            model_factory=lambda kw: None,
        )

        use_case = TrainModelUseCase(
            market,
            preprocessor,
            trainer,
            store,
            plot_dir=self.test_dir,
        )

        cfg = TimeSeriesConfig(ticker="FAKE", lookback=5, epochs=1, batch_size=8)
        result = use_case.execute(SimpleNamespace(config=cfg))
        self.assertIn("mae", result.metrics)


if __name__ == "__main__":
    unittest.main()
