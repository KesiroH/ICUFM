import csv
import json
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path


PRETRAIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PRETRAIN_ROOT))

from filter_mimiciii_overlaps import (
    Exclusion,
    count_dataset,
    filter_patient_data,
    load_approved_exclusions,
    publish_filtered_artifacts,
    sha256_file,
    validate_filtered_data,
)


FIELDS = [
    "mimiciii_subject_id",
    "mimiciv_subject_id",
    "mimiciii_index",
    "mimiciv_index",
    "decision",
]


def exclusion(index, mimiciii_id, mimiciv_id, mimiciv_index=None, decision="high_confidence"):
    return {
        "mimiciii_subject_id": str(mimiciii_id),
        "mimiciv_subject_id": str(mimiciv_id),
        "mimiciii_index": str(index),
        "mimiciv_index": str(index + 100 if mimiciv_index is None else mimiciv_index),
        "decision": decision,
    }


def write_exclusions(root, rows):
    path = Path(root) / "exclusions.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def patient_fixture(count=5):
    return {
        "x": [[[[(0, "feature", float(i), "unit")]]][0] for i in range(count)],
        "y": [[(24 + i, i % 2)] for i in range(count)],
        "name": [f"p{i}" for i in range(count)],
        "offsets": [[i * 10] for i in range(count)],
        "format_version": "fixture-v1",
    }


class ApprovedExclusionTests(unittest.TestCase):
    def test_loads_valid_unique_high_confidence_rows(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_exclusions(td, [
                exclusion(1, "p1", "q1"),
                exclusion(3, "p3", "q3"),
            ])
            rows = load_approved_exclusions(path, expected_count=2)
        self.assertEqual([row.mimiciii_index for row in rows], [1, 3])
        self.assertEqual(rows[0].mimiciii_subject_id, "p1")

    def test_rejects_duplicate_mimiciii_indices(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_exclusions(td, [
                exclusion(1, "p1", "q1", mimiciv_index=101),
                exclusion(1, "p2", "q2", mimiciv_index=102),
            ])
            with self.assertRaisesRegex(ValueError, "duplicate MIMIC-III index"):
                load_approved_exclusions(path, expected_count=2)

    def test_rejects_duplicate_subjects_on_either_side(self):
        cases = [
            ([exclusion(1, "p1", "q1"), exclusion(2, "p1", "q2")],
             "duplicate MIMIC-III subject ID"),
            ([exclusion(1, "p1", "q1"), exclusion(2, "p2", "q1")],
             "duplicate MIMIC-IV subject ID"),
        ]
        for rows, message in cases:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as td:
                path = write_exclusions(td, rows)
                with self.assertRaisesRegex(ValueError, message):
                    load_approved_exclusions(path, expected_count=2)

    def test_rejects_non_high_confidence_and_wrong_count(self):
        with tempfile.TemporaryDirectory() as td:
            path = write_exclusions(td, [exclusion(1, "p1", "q1", decision="review")])
            with self.assertRaisesRegex(ValueError, "not high_confidence"):
                load_approved_exclusions(path, expected_count=1)

            path = write_exclusions(td, [exclusion(1, "p1", "q1")])
            with self.assertRaisesRegex(ValueError, "expected 2 exclusions, found 1"):
                load_approved_exclusions(path, expected_count=2)


class PatientFilteringTests(unittest.TestCase):
    def test_counts_complete_dataset_with_window_filter(self):
        data = patient_fixture(3)
        data["x"] = [
            [[(0, "a", 1.0, "u"), (335, "b", 2.0, "u"),
              (336, "c", 3.0, "u")]],
            [[(1, "a", 1.0, "u")], [(400, "a", 2.0, "u")]],
            [],
        ]
        self.assertEqual(
            count_dataset(data, window=336),
            {"patients": 3, "icu_stays": 3, "events": 3},
        )

    def test_filters_aligned_arrays_and_remaps_source_shuffle(self):
        data = patient_fixture(5)
        rows = [Exclusion(1, 101, "p1", "q1")]
        filtered, new_index, stats = filter_patient_data(
            data, [3, 0, 4, 1, 2], rows
        )
        self.assertEqual(filtered["name"], ["p0", "p2", "p3", "p4"])
        self.assertEqual(new_index, [2, 0, 3, 1])
        self.assertEqual(stats["source_patients"], 5)
        self.assertEqual(stats["removed_patients"], 1)
        self.assertEqual(stats["output_patients"], 4)
        self.assertEqual(filtered["format_version"], "fixture-v1")
        self.assertEqual(filtered["x"][1], data["x"][2])
        validate_filtered_data(filtered, new_index, expected_patients=4)

    def test_rejects_source_name_mismatch_and_invalid_index(self):
        data = patient_fixture(3)
        with self.assertRaisesRegex(ValueError, "subject ID mismatch"):
            filter_patient_data(data, [0, 1, 2], [Exclusion(1, 101, "wrong", "q1")])
        with self.assertRaisesRegex(ValueError, "out of range"):
            filter_patient_data(data, [0, 1, 2], [Exclusion(3, 103, "p3", "q3")])
        with self.assertRaisesRegex(ValueError, "complete permutation"):
            filter_patient_data(data, [0, 0, 2], [Exclusion(1, 101, "p1", "q1")])

    def test_rejects_ambiguous_additional_patient_aligned_field(self):
        data = patient_fixture(3)
        data["unknown_patient_field"] = ["a", "b", "c"]
        with self.assertRaisesRegex(ValueError, "ambiguous patient-aligned field"):
            filter_patient_data(data, [0, 1, 2], [Exclusion(1, 101, "p1", "q1")])


class ArtifactPublicationTests(unittest.TestCase):
    def test_publishes_validated_artifacts_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source_pkl = root / "source.pkl"
            source_index = root / "source_index.pkl"
            output_pkl = root / "output.pkl"
            output_index = root / "output_index.pkl"
            provenance = root / "provenance.json"
            data = patient_fixture(4)
            with source_pkl.open("wb") as handle:
                pickle.dump(data, handle)
            with source_index.open("wb") as handle:
                pickle.dump([2, 0, 3, 1], handle)
            source_hash = sha256_file(source_pkl)

            result = publish_filtered_artifacts(
                source_pkl=source_pkl,
                source_index=source_index,
                exclusions=[Exclusion(1, 101, "p1", "q1")],
                output_pkl=output_pkl,
                output_index=output_index,
                provenance_path=provenance,
                expected_source_hashes={
                    "mimiciii_pkl": source_hash,
                    "mimiciii_index": sha256_file(source_index),
                },
                mimiciv_counts={
                    "patients": 10, "stays": 20, "events": 30,
                },
            )
            first_output_hash = sha256_file(output_pkl)
            second = publish_filtered_artifacts(
                source_pkl=source_pkl,
                source_index=source_index,
                exclusions=[Exclusion(1, 101, "p1", "q1")],
                output_pkl=output_pkl,
                output_index=output_index,
                provenance_path=provenance,
                expected_source_hashes={
                    "mimiciii_pkl": source_hash,
                    "mimiciii_index": sha256_file(source_index),
                },
                mimiciv_counts={
                    "patients": 10, "stays": 20, "events": 30,
                },
            )

            self.assertEqual(result["counts"]["output_patients"], 3)
            self.assertEqual(result["table_counts"]["patients"], 13)
            self.assertEqual(result["table_counts"]["icu_stays"], 23)
            self.assertEqual(result["table_counts"]["events"], 33)
            self.assertEqual(second["outputs"]["pkl"]["sha256"], first_output_hash)
            self.assertEqual(sha256_file(source_pkl), source_hash)
            with provenance.open(encoding="utf-8") as handle:
                saved = json.load(handle)
            self.assertEqual(saved["counts"]["removed_patients"], 1)
            self.assertFalse(list(root.glob("*.tmp.*")))

    def test_refuses_conflicting_existing_outputs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source_pkl = root / "source.pkl"
            source_index = root / "source_index.pkl"
            output_pkl = root / "output.pkl"
            with source_pkl.open("wb") as handle:
                pickle.dump(patient_fixture(2), handle)
            with source_index.open("wb") as handle:
                pickle.dump([0, 1], handle)
            output_pkl.write_bytes(b"conflict")
            with self.assertRaisesRegex(FileExistsError, "conflicting output"):
                publish_filtered_artifacts(
                    source_pkl=source_pkl,
                    source_index=source_index,
                    exclusions=[Exclusion(1, 101, "p1", "q1")],
                    output_pkl=output_pkl,
                    output_index=root / "output_index.pkl",
                    provenance_path=root / "provenance.json",
                    expected_source_hashes={
                        "mimiciii_pkl": sha256_file(source_pkl),
                        "mimiciii_index": sha256_file(source_index),
                    },
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
