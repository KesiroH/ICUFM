"""Use synthetic inputs to verify cluster bootstrap, permutation, and private-manifest adapters.

Tests retain their original bootstrap/multiplicity rules without depending on
patient files or legacy release drivers."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from utils.bootstrap import (
    PredictionTable, bootstrap_cohort, resample_cluster_rows,
)
from utils.permutation import permute_within_timestamps


ROOT = Path(__file__).resolve().parents[1]


class TestReviewStatistics(unittest.TestCase):
    def tables(self):
        labels = np.asarray([0, 0, 1, 1, 0, 1])
        sample_ids = np.arange(6)
        clusters = np.asarray([0, 0, 1, 1, 2, 3])
        return {
            "target": PredictionTable(
                labels, np.asarray([0.1, 0.2, 0.8, 0.9, 0.3, 0.7]),
                sample_ids, clusters),
            "comparator": PredictionTable(
                labels, np.asarray([0.4, 0.3, 0.6, 0.5, 0.7, 0.55]),
                sample_ids, clusters),
        }

    def test_cluster_resampling_preserves_all_stays_and_multiplicity(self):
        rows = resample_cluster_rows(
            np.asarray([0, 0, 1, 2, 2]), np.asarray([2, 0, 2]))
        self.assertEqual(rows.tolist(), [3, 4, 0, 1, 3, 4])

    def test_patient_cluster_bootstrap_is_deterministic_and_paired(self):
        tables = self.tables()
        pairs = [("target-comparator", "target", "comparator")]
        first = bootstrap_cohort(tables, pairs, n_boot=20, seed=3407)
        second = bootstrap_cohort(tables, pairs, n_boot=20, seed=3407)
        self.assertEqual(first, second)
        self.assertEqual(first["valid_bootstraps"], 20)
        for metric in ("auprc", "auroc"):
            self.assertAlmostEqual(
                first["differences"]["target-comparator"][metric]["point"],
                first["models"]["target"][metric]["point"]
                - first["models"]["comparator"][metric]["point"])

    def test_bootstrap_rejects_unaligned_patient_rows(self):
        tables = self.tables()
        table = tables["comparator"]
        tables["comparator"] = PredictionTable(
            table.labels, table.scores, table.sample_ids[::-1], table.cluster_ids)
        with self.assertRaisesRegex(ValueError, "sample_ids are not aligned"):
            bootstrap_cohort(tables, [], n_boot=5, seed=3407)

    def test_timestamp_permutation_preserves_timestamp_groups(self):
        batch = {
            "time": torch.tensor([[0.0, 0.0, 1.0, 1.0]]),
            "lab": torch.tensor([[[1.0], [2.0], [3.0], [4.0]]]),
            "value": torch.tensor([[10, 20, 30, 40]]),
            "cat_type": torch.tensor([[0, 1, 0, 1]]),
            "cat_value_raw": torch.tensor([[[5.0], [6.0], [7.0], [8.0]]]),
            "length": torch.tensor([4]), "labels": torch.tensor([1]),
        }
        changed = permute_within_timestamps(batch, np.random.default_rng(3))
        self.assertTrue(torch.equal(changed["time"], batch["time"]))
        self.assertEqual(sorted(changed["value"][0, :2].tolist()), [10, 20])
        self.assertEqual(sorted(changed["value"][0, 2:].tolist()), [30, 40])
        self.assertTrue(torch.equal(changed["labels"], batch["labels"]))
        self.assertTrue(torch.equal(changed["value"], changed["lab"].squeeze(-1) * 10))

    def test_manifest_cli_is_aggregate_only_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = {}
            for name, table in self.tables().items():
                path = root / f"{name}.npz"
                np.savez(path, labels=table.labels, scores=table.scores,
                         sample_ids=table.sample_ids, cluster_ids=table.cluster_ids)
                paths[name] = path.name
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"cohorts": [{
                "cohort_id": "synthetic", "tables": paths,
                "pairs": [["target-comparator", "target", "comparator"]],
            }]}), encoding="utf-8")
            output = root / "aggregate.json"
            command = [sys.executable, "-B", str(ROOT / "scripts/review/bootstrap.py"),
                       "--manifest", str(manifest), "--output", str(output),
                       "--replicates", "20"]
            completed = subprocess.run(command, capture_output=True, text=True, cwd=root)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            raw = output.read_text(encoding="utf-8")
            result = json.loads(raw)
            self.assertEqual(result["analysis"]["seed"], 3407)
            self.assertEqual(result["cohorts"][0]["valid_bootstraps"], 20)
            for private_field in ("labels", "scores", "sample_ids", "cluster_ids"):
                self.assertNotIn(f'"{private_field}"', raw)
            self.assertNotIn(str(root), raw)
            repeated = subprocess.run(command, capture_output=True, text=True, cwd=root)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertEqual(output.read_text(encoding="utf-8"), raw)


if __name__ == "__main__":
    unittest.main()
