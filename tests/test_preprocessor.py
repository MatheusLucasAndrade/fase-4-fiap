from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from stock_predictor.infrastructure.preprocessing.time_series_preprocessor import (
    TimeSeriesPreprocessor,
)


class TimeSeriesPreprocessorTests(unittest.TestCase):
    def test_fit_transform_builds_windows(self) -> None:
        frame = pd.DataFrame(
            {
                "Date": pd.date_range("2024-01-01", periods=40, freq="D"),
                "Open": np.linspace(10, 20, 40),
                "High": np.linspace(10.5, 20.5, 40),
                "Low": np.linspace(9.5, 19.5, 40),
                "Close": np.linspace(10.2, 20.2, 40),
                "Volume": np.linspace(1000, 5000, 40),
            }
        )

        preprocessor = TimeSeriesPreprocessor()
        dataset = preprocessor.fit_transform(
            frame,
            lookback=5,
            target_column="Close",
            validation_ratio=0.2,
            test_ratio=0.1,
            feature_set="technical",
            target_mode="price",
        )

        self.assertEqual(dataset.x_train.shape[1:], (5, len(dataset.feature_columns)))
        self.assertEqual(dataset.y_train.ndim, 1)
        self.assertTrue(dataset.feature_columns)


if __name__ == "__main__":
    unittest.main()
