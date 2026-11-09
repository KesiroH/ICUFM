import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dataset.pretrain_mortality import build_public_test_metadata
from main_finetune_renmin import write_prediction_artifact


class TestPublicTestMetadata(unittest.TestCase):
    def test_filters_short_stays_and_keeps_patient_clusters(self):
        flat_x = [
            [(0, "a", 1, "u")] * 5,
            [(0, "a", 1, "u")] * 4,
            [(0, "a", 1, "u")] * 6,
        ]
        sample_ids, cluster_ids = build_public_test_metadata(
            flat_x, ["0_0", "0_1", "1_0"], [0, 1, 2], min_items=5
        )
        np.testing.assert_array_equal(
            sample_ids, np.array([0, 2], dtype=np.int64)
        )
        np.testing.assert_array_equal(
            cluster_ids, np.array([0, 1], dtype=np.int64)
        )

    def test_same_patient_stays_share_cluster(self):
        flat_x = [[(0, "a", 1, "u")] * 5 for _ in range(3)]
        sample_ids, cluster_ids = build_public_test_metadata(
            flat_x, ["8_0", "8_1", "9_0"], [0, 1, 2]
        )
        np.testing.assert_array_equal(sample_ids, np.array([0, 1, 2]))
        np.testing.assert_array_equal(cluster_ids, np.array([0, 0, 1]))


class TestPredictionArtifact(unittest.TestCase):
    def test_writes_probabilities_labels_and_ids(self):
        dataset = SimpleNamespace(
            sample_ids=np.array([10, 11], dtype=np.int64),
            cluster_ids=np.array([3, 3], dtype=np.int64),
        )
        args = SimpleNamespace(dataset="mimiciii_mortality", seed=7778)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "test_predictions.npz"
            write_prediction_artifact(
                output,
                torch.tensor([[0.0, 2.0], [1.0, 0.0]]),
                torch.tensor([1, 0]),
                dataset,
                args,
                Path("checkpoint-prc.pth"),
            )
            with np.load(output) as saved:
                np.testing.assert_array_equal(saved["labels"], np.array([1, 0]))
                np.testing.assert_array_equal(saved["sample_ids"], np.array([10, 11]))
                np.testing.assert_array_equal(saved["cluster_ids"], np.array([3, 3]))
                self.assertTrue(np.all((saved["scores"] > 0) & (saved["scores"] < 1)))
            metadata = json.loads(output.with_suffix(".json").read_text())
            self.assertEqual(metadata["dataset"], "mimiciii_mortality")
            self.assertEqual(metadata["seed"], 7778)

    def test_rejects_misaligned_metadata(self):
        dataset = SimpleNamespace(
            sample_ids=np.array([1]), cluster_ids=np.array([1])
        )
        args = SimpleNamespace(dataset="mimiciii_mortality", seed=7778)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Prediction count"):
                write_prediction_artifact(
                    Path(tmp) / "bad.npz",
                    torch.zeros(2, 2),
                    torch.tensor([0, 1]),
                    dataset,
                    args,
                    Path("checkpoint-prc.pth"),
                )


if __name__ == "__main__":
    unittest.main()
