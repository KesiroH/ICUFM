"""Regress three-outcome patient splits/80 folds, cache migration, and artifact gates."""

import copy
import hashlib
import json
import os
import pickle
import tempfile
import unittest
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np

import renmin_more_time as R


def synthetic_data(n_patients=120):
    """Create multi-stay patients with differing labels; aggregate by patient OR before stratification."""
    names, labels, events = [], [], []
    for patient in range(n_patients):
        for stay in range(1 + patient % 3):
            names.append(f"patient{patient}_{stay}")
            labels.append([int(patient % 5 == 0 and stay == 0),
                           int(patient % 7 == 0),
                           int(patient % 3 == 0 and stay == 0)])
            events.append([(float(hour), "lab", 1.0, "unit") for hour in range(6)])
    start = datetime(2024, 1, 1)
    return {"names": names, "y": labels, "x": events,
            "icu_intime": [start] * len(names),
            "icu_outtime": [start + timedelta(hours=240)] * len(names),
            "crrt_time_steps": [(None, 100)] * len(names)}


def patient_folds(names, folds):
    result = defaultdict(set)
    for fold_id, indices in enumerate(folds):
        for index in indices:
            result[R._patient_of(names[index])].add(fold_id)
    return result


class TestPatientThreeFolds(unittest.TestCase):
    def setUp(self):
        self.data = synthetic_data()
        self.names = self.data["names"]
        self.labels = self.data["y"]

    def test_all_stays_of_patient_have_one_partition_and_one_fold(self):
        payload = R.build_patient3_partitions(self.labels, self.names, 67736)
        audit = R.validate_patient_partitions(
            self.names, payload["train"], payload["validation"], payload["test"],
            payload["folds"], 80)
        self.assertEqual(audit["cross_partition_patients"], 0)
        self.assertEqual(audit["cross_fold_patients"], 0)
        self.assertEqual(audit["n_folds"], 80)
        self.assertEqual(payload["schema_version"], 3)
        self.assertEqual(payload["protocol"], "v3_patient3_hospital_mortality_v2")
        self.assertEqual(payload["stratify_labels"], [0, 1, 2])
        self.assertEqual(payload["stratify_outcomes"][0], "in-hospital mortality")
        self.assertEqual(len(payload["stratify_outcomes"]), 3)
        self.assertTrue(all(len(ids) == 1 for ids in
                            patient_folds(self.names, payload["folds"]).values()))

    def test_hospital_stratification_rejects_four_column_inputs(self):
        with self.assertRaisesRegex(ValueError, "exactly three columns"):
            R.build_patient3_partitions(
                [row + [0] for row in self.labels], self.names, 67736)

    def test_hospital_labels_must_be_nonmissing_binary_values(self):
        for invalid in (None, float("nan"), 2, -1, "1"):
            altered = copy.deepcopy(self.labels)
            altered[0][1] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                R.build_patient3_partitions(altered, self.names, 67736)

    def test_shared_split_helpers_accept_explicit_public_columns(self):
        public_labels = [row + [0] for row in self.labels]
        train, validation, test = R._compute_patient_level_split(
            public_labels, self.names, 67736, stratify_labels=(0, 1, 2, 3))
        folds = R._compute_fewshot_folds(
            public_labels, train, 67736, 80, names=self.names,
            stratify_labels=(0, 1, 2, 3))
        audit = R.validate_patient_partitions(
            self.names, train, validation, test, folds, 80)
        self.assertEqual(audit["cross_partition_patients"], 0)
        self.assertEqual(audit["cross_fold_patients"], 0)

    def test_rng_noise_does_not_change_patient_folds(self):
        first = R.build_patient3_partitions(self.labels, self.names, 67736)
        np.random.seed(947)
        np.random.random(45)
        second = R.build_patient3_partitions(self.labels, self.names, 67736)
        self.assertEqual(first, second)

    def test_patient_or_labels_are_equivalent_to_aggregated_single_stays(self):
        raw = R._compute_fewshot_folds(
            self.labels, list(range(len(self.labels))), 67736, 10, names=self.names)
        grouped = defaultdict(list)
        for i, name in enumerate(self.names):
            grouped[R._patient_of(name)].append(i)
        labels = [[int(any(self.labels[i][j] for i in ids)) for j in range(3)]
                  for ids in grouped.values()]
        names = [name + "_one" for name in grouped]
        single = R._compute_fewshot_folds(
            labels, list(range(len(labels))), 67736, 10, names=names)
        raw_patients = [{R._patient_of(self.names[i]) for i in f} for f in raw]
        single_patients = [{R._patient_of(names[i]) for i in f} for f in single]
        self.assertEqual(raw_patients, single_patients)

    def test_six_budgets_use_nested_complete_patient_prefixes(self):
        payload = R.build_patient3_partitions(self.labels, self.names, 67736)
        previous = set()
        for k in (1, 2, 4, 8, 16, 80):
            selected = set(R._select_fewshot_folds(payload["folds"], k / 80))
            self.assertTrue(previous <= selected)
            selected_patients = {R._patient_of(self.names[i]) for i in selected}
            expected = {i for i in payload["train"]
                        if R._patient_of(self.names[i]) in selected_patients}
            self.assertEqual(selected, expected)
            previous = selected
        self.assertEqual(previous, set(payload["train"]))

    def test_validator_rejects_patient_crossing_folds_not_just_stay_overlap(self):
        names = ["p_0", "p_1", "q_0", "r_0"]
        with self.assertRaisesRegex(ValueError, "crosses multiple folds"):
            R.validate_patient_partitions(names, [0, 1], [2], [3], [[0], [1]], 2)

    def test_validator_rejects_patient_crossing_partitions(self):
        with self.assertRaisesRegex(ValueError, "Patients cross"):
            R.validate_patient_partitions(
                ["p_0", "p_1", "q_0", "r_0"], [0], [1, 2], [3], [[0], []], 2)

    def test_validator_rejects_float_duplicate_and_out_of_range_indices(self):
        names = ["p_0", "q_0", "r_0", "s_0"]
        for train in ([0.0, 1], [0, 0, 1], [0, 5], [True, 0]):
            with self.subTest(train=train), self.assertRaises(ValueError):
                R.validate_patient_partitions(names, train, [2], [3], [[0], [1]], 2)

    def test_patient_count_less_than_folds_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "patients"):
            R._compute_fewshot_folds([[0, 0, 0]] * 4, [0, 1, 2, 3], 1, 4,
                                     names=["p_0", "p_1", "q_0", "q_1"])


    def test_old_checkpoint_cannot_silently_evaluate_new_partition(self):
        payload = R.build_patient3_partitions(self.labels, self.names, 67736)
        with tempfile.TemporaryDirectory() as temporary:
            data_path = Path(temporary) / "data.pkl"
            data_path.write_bytes(pickle.dumps(self.data))
            expected = R.renmin_split_contract(
                self.labels, self.names, payload["train"], payload["validation"],
                payload["test"], payload["folds"], 67736, 1.0, data_path=data_path)
        with self.assertRaisesRegex(ValueError, "Checkpoint is not bound"):
            R.validate_renmin_checkpoint_contract({"epoch": 25}, expected)
        R.validate_renmin_checkpoint_contract({"renmin_split_contract": expected}, expected)
        different = dict(expected, few_shot_ratio=0.0125)
        with self.assertRaises(ValueError):
            R.validate_renmin_checkpoint_contract({"renmin_split_contract": different}, expected)
        previous = dict(expected, protocol="v3_preview_patient3_v1", schema_version=2)
        with self.assertRaises(ValueError):
            R.validate_renmin_checkpoint_contract({"renmin_split_contract": previous}, expected)
        R.validate_renmin_checkpoint_contract({"epoch": 25}, None)


class TestPatientThreeArtifacts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = synthetic_data()
        self.data_path = self.root / "data.pkl"
        self.write_data(self.data)
        with open(R._vent_intervals_sidecar_path(self.data_path), "wb") as handle:
            pickle.dump({name: [(1, 100)] for name in self.data["names"]}, handle)

    def write_data(self, data):
        with self.data_path.open("wb") as handle:
            pickle.dump(data, handle)

    def load(self):
        return R._load_data_common(self.data_path, 67736)

    def cache_path(self):
        return Path(R._split_cache_path(self.data_path, 67736, 80))

    def test_old_cache_is_not_loaded_or_overwritten_and_new_cache_is_private(self):
        old = self.root / ".split_cache/data_seed67736_nf80.pkl"
        old.parent.mkdir()
        old.write_bytes(b"not-a-current-cache")
        old_patient = self.root / ".split_cache_patient3_v1/data_seed67736_nf80.json"
        old_patient.parent.mkdir()
        old_patient.write_bytes(b"not-a-current-patient-cache")
        first = self.load()
        self.assertEqual(old.read_bytes(), b"not-a-current-cache")
        self.assertEqual(old_patient.read_bytes(), b"not-a-current-patient-cache")
        self.assertEqual(self.cache_path().parent.name, ".split_cache_patient3_v2")
        if os.name != "nt":
            self.assertEqual(self.cache_path().stat().st_mode & 0o777, 0o600)
        with patch.object(R, "build_patient3_partitions", side_effect=AssertionError("cache miss")):
            second = self.load()
        self.assertEqual(first[3:], second[3:])

    def test_cache_rejects_wrong_label_schema(self):
        self.load()
        cache = json.loads(self.cache_path().read_text())
        cache["meta"]["stratify_labels"] = [0, 1, 2, 3]
        self.cache_path().write_text(json.dumps(cache))
        with patch.object(R, "build_patient3_partitions", wraps=R.build_patient3_partitions) as build:
            self.load()
        build.assert_called_once()

    def test_cache_rejects_previous_patient_protocol(self):
        self.load()
        cache = json.loads(self.cache_path().read_text())
        cache["meta"].update(protocol="v3_preview_patient3_v1", schema_version=2)
        self.cache_path().write_text(json.dumps(cache))
        with patch.object(R, "build_patient3_partitions", wraps=R.build_patient3_partitions) as build:
            self.load()
        build.assert_called_once()

    def test_cache_rejects_corrupt_patient_membership(self):
        self.load()
        cache = json.loads(self.cache_path().read_text())
        mapping = patient_folds(self.data["names"], cache["folds"])
        patient = next(p for p, fs in mapping.items()
                       if sum(R._patient_of(self.data["names"][i]) == p
                              for i in cache["train"]) > 1)
        source = next(iter(mapping[patient]))
        index = next(i for i in cache["folds"][source]
                     if R._patient_of(self.data["names"][i]) == patient)
        cache["folds"][source].remove(index)
        cache["folds"][(source + 1) % 80].append(index)
        self.cache_path().write_text(json.dumps(cache))
        self.load()
        fixed = json.loads(self.cache_path().read_text())
        self.assertTrue(all(len(ids) == 1 for ids in
                            patient_folds(self.data["names"], fixed["folds"]).values()))

    def test_changed_order_or_labels_invalidates_even_if_mtime_kept(self):
        self.load()
        previous = json.loads(self.cache_path().read_text())["meta"]["identity_sha256"]
        stat = self.data_path.stat()
        self.data["y"][0][0] = 1 - self.data["y"][0][0]
        self.write_data(self.data)
        with open(R._vent_intervals_sidecar_path(self.data_path), "wb") as handle:
            pickle.dump({name: [(1, 100)] for name in self.data["names"]}, handle)
        os.utime(self.data_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.load()
        current = json.loads(self.cache_path().read_text())["meta"]["identity_sha256"]
        self.assertNotEqual(previous, current)

    def test_changed_inputs_invalidate_cache_even_with_same_labels_names_and_mtime(self):
        first = self.load()
        previous = json.loads(self.cache_path().read_text())["meta"]
        stat = self.data_path.stat()
        self.data["x"][0][0] = (0.0, "new_lab", 2.0, "unit")
        self.write_data(self.data)
        os.utime(self.data_path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        with patch.object(R, "build_patient3_partitions", wraps=R.build_patient3_partitions) as build:
            second = self.load()
        build.assert_called_once()
        current = json.loads(self.cache_path().read_text())["meta"]
        self.assertEqual(previous["identity_sha256"], current["identity_sha256"])
        self.assertNotEqual(previous["data_sha256"], current["data_sha256"])
        self.assertEqual(first[3:], second[3:])

    def test_checkpoint_contract_binds_full_input_with_unchanged_labels_and_names(self):
        payload = R.build_patient3_partitions(self.data["y"], self.data["names"], 67736)
        def contract():
            return R.renmin_split_contract(
                self.data["y"], self.data["names"], payload["train"],
                payload["validation"], payload["test"], payload["folds"],
                67736, 1.0, data_path=self.data_path)
        previous = contract()
        self.data["x"][0][0] = (0.0, "new_lab", 2.0, "unit")
        self.write_data(self.data)
        current = contract()
        self.assertEqual(previous["identity_sha256"], current["identity_sha256"])
        self.assertNotEqual(previous["data_sha256"], current["data_sha256"])
        with self.assertRaises(ValueError):
            R.validate_renmin_checkpoint_contract(
                {"renmin_split_contract": previous}, current)

    def test_delayed_loader_contract_binds_ventilation_content(self):
        sidecar = Path(R._vent_intervals_sidecar_path(self.data_path))
        sidecar.write_bytes(pickle.dumps(
            {name: [(1, 60)] for name in self.data["names"]}))
        _, _, previous_test, _ = R.load_renmin_delayed_weaning_time(
            data_path=self.data_path)
        previous = previous_test.renmin_split_contract
        cache_bytes = self.cache_path().read_bytes()
        sidecar.write_bytes(pickle.dumps(
            {name: [(1, 200)] for name in self.data["names"]}))
        _, _, current_test, _ = R.load_renmin_delayed_weaning_time(
            data_path=self.data_path)
        current = current_test.renmin_split_contract
        for key in ("data_sha256", "identity_sha256",
                    "partition_indices_sha256", "few_shot_ratio"):
            self.assertEqual(previous[key], current[key])
        self.assertNotEqual(previous["ventilation_sha256"],
                            current["ventilation_sha256"])
        self.assertEqual(current["ventilation_sha256"], R._sha256_file(sidecar))
        self.assertEqual(self.cache_path().read_bytes(), cache_bytes)
        self.assertEqual(previous_test.sample_ids.tolist(), current_test.sample_ids.tolist())
        self.assertTrue(all(row["labels"] == 0 for row in previous_test.data))
        self.assertTrue(all(row["labels"] == 1 for row in current_test.data))
        with self.assertRaises(ValueError):
            R.validate_renmin_checkpoint_contract(
                {"renmin_split_contract": previous}, current)

    def test_mortality_crrt_contracts_ignore_unrelated_ventilation_changes(self):
        loaders = (R.load_renmin_mortality_more, R.load_renmin_crrt_time)
        previous = {loader.__name__: loader(data_path=self.data_path)[2].renmin_split_contract
                    for loader in loaders}
        sidecar = Path(R._vent_intervals_sidecar_path(self.data_path))
        sidecar.write_bytes(pickle.dumps(
            {name: [(1, 200)] for name in self.data["names"]}))
        missing = self.root / "absent_ventilation.pkl"
        with patch.object(R, "_vent_intervals_sidecar_path", return_value=missing):
            for loader in loaders:
                with self.subTest(loader=loader.__name__):
                    current = loader(data_path=self.data_path)[2].renmin_split_contract
                    self.assertNotIn("ventilation_sha256", current)
                    self.assertEqual(previous[loader.__name__], current)

    def test_hospital_loaders_reject_four_column_inputs(self):
        self.data["y"] = [row + [0] for row in self.data["y"]]
        self.write_data(self.data)
        for loader in (R.load_renmin_mortality_more, R.load_renmin_crrt_time,
                       R.load_renmin_delayed_weaning_time):
            with self.subTest(loader=loader.__name__), self.assertRaisesRegex(
                    ValueError, "exactly three columns"):
                loader(data_path=self.data_path)

    def test_hospital_loader_rejects_misaligned_sample_arrays(self):
        self.data["x"].pop()
        self.write_data(self.data)
        with self.assertRaisesRegex(ValueError, "matching sample counts"):
            self.load()

    def test_crrt_without_event_time_uses_column_one(self):
        self.data["y"][:3] = [[0, 1, 0], [0, 0, 1], [0, 1, 1]]
        self.data["crrt_time_steps"][:3] = [None, None, (None, 100)]
        self.write_data(self.data)
        retained = R._filter_landmark(self.data_path, "crrt", [[0, 1, 2]])
        self.assertEqual(retained, [[1, 2]])

    def test_mortality_landmark_retains_death_at_or_after_48_hours(self):
        self.data["death_time_steps"] = [(None, 47.9), (None, 48), (None, 200)] + \
            [None] * (len(self.data["names"]) - 3)
        self.write_data(self.data)
        retained = R._filter_landmark(self.data_path, "mortality", [[0, 1, 2]])
        self.assertEqual(retained, [[1, 2]])

    def test_crrt_loader_reads_column_one(self):
        _, _, test, _ = R.load_renmin_crrt_time(data_path=self.data_path)
        expected = [self.data["y"][i][1] for i in test.sample_ids]
        self.assertEqual([row["labels"] for row in test.data], expected)

    def test_explicit_json_is_hash_bound_and_matches_default_loader(self):
        payload = R.build_patient3_partitions(self.data["y"], self.data["names"], 67736)
        payload["data_sha256"] = R._sha256_file(self.data_path)
        path = self.root / "partitions.json"
        R._atomic_write_json(path, payload)
        expected = self.load()
        actual = R._load_data_common(self.data_path, 67736, partitions_path=path)
        self.assertEqual(expected[3:], actual[3:])
        payload["stratify_labels"] = [0, 1, 2, 3]
        R._atomic_write_json(path, payload)
        with self.assertRaisesRegex(ValueError, "schema"):
            R._load_data_common(self.data_path, 67736, partitions_path=path)

    def test_default_loader_rejects_legacy_explicit_partitions(self):
        path = self.root / "legacy.pkl"
        with path.open("wb") as handle:
            pickle.dump({"schema_version": 1}, handle)
        with self.assertRaisesRegex(ValueError, "rejects legacy"):
            R._load_data_common(self.data_path, 67736, partitions_path=path)

    def test_explicit_json_rejects_previous_patient_schema(self):
        payload = R.build_patient3_partitions(self.data["y"], self.data["names"], 67736)
        payload.update(schema_version=2, protocol="v3_preview_patient3_v1",
                       data_sha256=R._sha256_file(self.data_path))
        path = self.root / "previous_partitions.json"
        R._atomic_write_json(path, payload)
        with self.assertRaisesRegex(ValueError, "schema_version"):
            R._load_data_common(self.data_path, 67736, partitions_path=path)

    def test_every_ddp_rank_enters_barrier_even_on_cache_hit(self):
        self.load()
        for rank in (0, 1):
            with self.subTest(rank=rank):
                with patch.object(R, "_ddp_info", return_value=(rank, 2, True)), \
                        patch("torch.distributed.barrier") as barrier, \
                        patch.object(R, "build_patient3_partitions",
                                     side_effect=AssertionError("unexpected recompute")):
                    self.load()
                barrier.assert_called_once()

    def test_preparation_writes_verified_private_artifacts_and_refuses_overwrite(self):
        from scripts.review.prepare_renmin_partitions import prepare

        output = self.root / "prepared"
        source_hash = R._sha256_file(self.data_path)
        report = prepare(self.data_path, output, include_task_counts=False)
        self.assertEqual(report["status"], "PASS_PATIENT3_PARTITIONS_AND_FOLDS")
        self.assertFalse(report["performance_recomputed"])
        self.assertEqual(report["cross_fold_patients"], 0)
        self.assertEqual(R._sha256_file(self.data_path), source_hash)
        if os.name != "nt":
            self.assertEqual((output / "partitions.json").stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            prepare(self.data_path, output, include_task_counts=False)

    def test_preparation_counts_crrt_from_column_one(self):
        from scripts.review.prepare_renmin_partitions import prepare
        output = self.root / "prepared_counts"
        prepare(self.data_path, output)
        rows = json.loads((output / "task_cohorts.json").read_text())
        actual = sum(row["positive_stays"] for row in rows
                     if row["task"] == "renmin_crrt_time"
                     and row["filter_stage"] == "after_min_inputs")
        self.assertEqual(actual, sum(row[1] for row in self.data["y"]))

    def test_preparation_rejects_four_columns_before_writing(self):
        from scripts.review.prepare_renmin_partitions import prepare
        self.data["y"] = [row + [0] for row in self.data["y"]]
        self.write_data(self.data)
        output = self.root / "invalid_prepared"
        with self.assertRaisesRegex(ValueError, "exactly three columns"):
            prepare(self.data_path, output, include_task_counts=False)
        self.assertFalse(output.exists())

    def test_three_task_loaders_attach_the_actual_partition_contract(self):
        for loader in (R.load_renmin_mortality_more, R.load_renmin_crrt_time,
                       R.load_renmin_delayed_weaning_time):
            with self.subTest(loader=loader.__name__):
                train, validation, test, _ = loader(
                    data_path=self.data_path, seed=67736, few_shot_ratio=1.0)
                self.assertEqual(test.renmin_split_contract["protocol"], R.RENMIN_SPLIT_PROTOCOL)
                self.assertEqual(test.renmin_split_contract["few_shot_ratio"], 1.0)
                self.assertEqual(test.renmin_split_contract["data_sha256"],
                                 R._sha256_file(self.data_path))
                self.assertEqual(test.renmin_split_contract["schema_version"], 3)
                self.assertEqual(sum(map(len, (train, validation, test))), len(self.data["names"]))


if __name__ == "__main__":
    unittest.main()
