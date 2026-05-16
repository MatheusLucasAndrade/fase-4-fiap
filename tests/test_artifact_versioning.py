from __future__ import annotations

import shutil
import time
import unittest
from pathlib import Path

from stock_predictor.infrastructure.model.artifact_store import TorchArtifactStore
from stock_predictor.infrastructure.model.simple_trainer import MeanPredictor


class ArtifactVersioningTests(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path("models_versioning_test")
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    def tearDown(self):
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    def test_retention_policy_keeps_last_n(self):
        store = TorchArtifactStore(
            root_dir=self.test_dir,
            model_factory=lambda kw: None,
            retention_policy=3,
        )

        for i in range(5):
            model = MeanPredictor(mean_value=float(i))
            metadata = {
                "model_name": "test_model",
                "metrics": {"mae": float(i * 0.1)},
                "model_kwargs": {},
            }
            scaler = {"test": "scaler"}

            store.save(model, scaler, metadata)
            time.sleep(0.01)

        artifacts = store.list_artifacts("test_model")
        self.assertEqual(
            len(artifacts), 3, f"Expected 3 artifacts, got {len(artifacts)}"
        )

        metrics_list = [a["metrics"]["mae"] for a in artifacts]
        self.assertTrue(
            all(
                metrics_list[i] <= metrics_list[i + 1]
                for i in range(len(metrics_list) - 1)
            ),
            "Metrics should be in increasing order (older models removed)",
        )

    def test_tag_artifact(self):
        store = TorchArtifactStore(
            root_dir=self.test_dir,
            model_factory=lambda kw: None,
        )

        model = MeanPredictor(mean_value=42.0)
        metadata = {
            "model_name": "prod_model",
            "metrics": {"mae": 0.1},
            "model_kwargs": {},
        }
        scaler = {"test": "scaler"}
        artifact = store.save(model, scaler, metadata)

        metadata_path = Path(artifact.metadata_path)
        stem = metadata_path.stem

        success = store.tag_artifact(stem, "production")
        self.assertTrue(success, "Failed to tag artifact")

        artifacts = store.list_artifacts("prod_model")
        self.assertEqual(len(artifacts), 1)
        self.assertIn("tags", artifacts[0])
        self.assertIn("production", artifacts[0]["tags"])

    def test_get_artifacts_by_tag(self):
        store = TorchArtifactStore(
            root_dir=self.test_dir,
            model_factory=lambda kw: None,
        )

        saved_stems = []
        for i in range(3):
            model = MeanPredictor(mean_value=float(i))
            metadata = {
                "model_name": "versioned_model",
                "metrics": {"mae": float(i * 0.1)},
                "model_kwargs": {},
            }
            scaler = {"test": "scaler"}
            artifact = store.save(model, scaler, metadata)
            stem = Path(artifact.metadata_path).stem
            saved_stems.append(stem)

            if i == 2:
                store.tag_artifact(stem, "stable")

            time.sleep(0.01)

        stable_artifacts = store.get_artifacts_by_tag("versioned_model", "stable")
        self.assertEqual(len(stable_artifacts), 1)
        self.assertIn("stable", stable_artifacts[0].get("tags", []))

    def test_cleanup_keeps_tagged_artifacts(self):
        store = TorchArtifactStore(
            root_dir=self.test_dir,
            model_factory=lambda kw: None,
            retention_policy=10,
        )

        saved_stems = []
        for i in range(3):
            model = MeanPredictor(mean_value=float(i))
            metadata = {
                "model_name": "cleanup_test",
                "metrics": {"mae": float(i * 0.1)},
                "model_kwargs": {},
            }
            scaler = {"test": "scaler"}
            artifact = store.save(model, scaler, metadata)
            stem = Path(artifact.metadata_path).stem
            saved_stems.append(stem)
            time.sleep(0.01)

        store.tag_artifact(saved_stems[1], "important")

        deleted = store.cleanup_all("cleanup_test", keep_tagged=True)
        self.assertEqual(deleted, 2, "Should delete 2 untagged artifacts")

        artifacts = store.list_artifacts("cleanup_test")
        self.assertEqual(len(artifacts), 1)
        self.assertIn("important", artifacts[0].get("tags", []))

    def test_cleanup_all_removes_everything(self):
        store = TorchArtifactStore(
            root_dir=self.test_dir,
            model_factory=lambda kw: None,
            retention_policy=10,
        )

        for i in range(3):
            model = MeanPredictor(mean_value=float(i))
            metadata = {
                "model_name": "full_cleanup_test",
                "metrics": {"mae": float(i * 0.1)},
                "model_kwargs": {},
            }
            scaler = {"test": "scaler"}
            artifact = store.save(model, scaler, metadata)
            stem = Path(artifact.metadata_path).stem
            store.tag_artifact(stem, "keep_me")
            time.sleep(0.01)

        deleted = store.cleanup_all("full_cleanup_test", keep_tagged=False)
        self.assertEqual(deleted, 3, "Should delete all 3 artifacts")

        artifacts = store.list_artifacts("full_cleanup_test")
        self.assertEqual(len(artifacts), 0)


if __name__ == "__main__":
    unittest.main()
