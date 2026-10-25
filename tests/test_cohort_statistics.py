"""Regress patient counting, boundary conditions, and timestamp denominators."""

import hashlib
import unittest

import numpy as np
import torch

from scripts.review.cohort_statistics import (
    SEED, STAGES, cohort_counts, histogram_quantile, sampler_schedule,
    timestamp_counts, validate_partitions,
)


class TestStatistics(unittest.TestCase):
    def test_patient_disjoint_partitions_and_order_binding(self):
        names = ["p1", "p2", "p3"]
        payload = {
            "schema_version": 1, "seed": SEED, "n_patients": 3,
            "data_sha256": "synthetic",
            "subject_order_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest(),
            "partitions": {"train": [0], "validation": [1], "test": [2]},
        }
        result = validate_partitions(payload, names, "synthetic")
        self.assertEqual(result["test"].tolist(), [2])
        with self.assertRaises(ValueError):
            validate_partitions(payload, names[::-1], "synthetic")
        payload["partitions"]["test"] = [0, 2]
        with self.assertRaises(ValueError):
            validate_partitions(payload, names, "synthetic")

    def test_before_filters_and_min_inputs_do_not_change_patient_partitions(self):
        event = lambda t: (t, "lab", 1.0, "unit")
        data = {
            "name": ["p1", "p2", "p3"],
            "x": [[[event(t) for t in (0, 1, 2, 3, 47)],
                   [event(t) for t in (0, 1, 2, 3, 48)]],
                  [[event(t) for t in range(6)]],
                  [[event(t) for t in range(6)]]],
            "y": [[(48, 1), (80, 0)], [(47, 1)], [(80, 1)]],
        }
        parts = {"train": np.array([0]), "validation": np.array([1]), "test": np.array([2])}
        rows, audit = cohort_counts(data, parts, "mimiciii")
        get = lambda stage, role: next(r for r in rows if r["filter_stage"] == stage and r["split"] == role)
        self.assertEqual(get(STAGES[0], "all")["icu_stays"], 4)
        self.assertEqual(get(STAGES[0], "all")["positive_patients"], 3)
        self.assertEqual(get(STAGES[1], "train")["icu_stays"], 2)
        self.assertEqual(get(STAGES[2], "train")["icu_stays"], 1)
        self.assertEqual(get(STAGES[2], "train")["positive_stays"], 1)
        self.assertEqual(get(STAGES[1], "validation")["icu_stays"], 0)
        self.assertFalse(audit["icu_landmark_metadata_available"])
        self.assertEqual(parts["train"].tolist(), [0])
        self.assertEqual(len(data["x"][0][1]), 5)

    def test_eicu_keeps_short_stays_without_landmark(self):
        data = {"name": ["p1", "p2", "p3"],
                "x": [[[(i, "lab", 1, "u") for i in range(5)]] for _ in range(3)],
                "y": [[(2, 1)], [(3, 0)], [(4, 0)]]}
        parts = {"train": np.array([0]), "validation": np.array([1]), "test": np.array([2])}
        rows, _ = cohort_counts(data, parts, "eicu")
        final = next(r for r in rows if r["filter_stage"] == STAGES[2] and r["split"] == "all")
        self.assertEqual(final["icu_stays"], 3)

    def test_timestamp_groups_are_chunk_local_and_quantiles_weighted(self):
        records = [{"time": np.array([0, 0, 1]), "length": 3},
                   {"time": np.array([1, 1, 1, 1]), "length": 4}]
        row, lengths = timestamp_counts(records)
        self.assertEqual(row["training_chunks"], 2)
        self.assertEqual(row["retained_event_positions"], 7)
        self.assertEqual(row["timestamp_groups"], 3)
        self.assertEqual(row["multi_event_timestamp_groups"], 2)
        self.assertEqual(row["events_per_multi_timestamp_median"], 3.0)
        self.assertEqual(lengths.tolist(), [3, 4])
        self.assertAlmostEqual(histogram_quantile({2: 2, 8: 1}, .75), 5.0)

    def test_sampler_schedule_uses_epoch_specific_truncated_indices(self):
        lengths = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)
        result = sampler_schedule(lengths, epochs=2, world_size=4, per_rank_batch=32)
        expected = sum(int(lengths[torch.randperm(6, generator=torch.Generator().manual_seed(SEED + e)).numpy()[:4]].sum()) for e in range(2))
        self.assertEqual(result["processed_event_positions"], expected)
        self.assertEqual(result["processed_chunks"], 8)
        self.assertEqual(result["optimizer_steps"], 2)


if __name__ == "__main__":
    unittest.main()
