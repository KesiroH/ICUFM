import csv
import hashlib
import json
import pickle
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys

from match_mimic_patients import (
    build_anchor_index,
    calibrate_thresholds,
    classify_matches,
    generate_candidates,
    hard_fields_compatible,
    normalize_category,
    normalize_feature,
    normalize_unit,
    rank_matches,
    load_signature_cache,
    save_signature_cache,
    run_matching,
    score_pair,
    summarize_patient,
    validate_dataset,
)


class NormalizationTests(unittest.TestCase):
    def test_feature_aliases(self):
        pairs = [
            ("HR", "Heart Rate"),
            ("RR", "Respiratory Rate"),
            ("SBP", "Non Invasive Blood Pressure systolic"),
            ("DBP", "Non Invasive Blood Pressure diastolic"),
            ("MBP", "Non Invasive Blood Pressure mean"),
            ("O2 Saturation", "O2 saturation pulseoxymetry"),
        ]
        for left, right in pairs:
            self.assertEqual(normalize_feature(left), normalize_feature(right))

    def test_normalizes_whitespace_case_and_categories(self):
        self.assertEqual(normalize_feature("  Platelet   Count "), "platelet_count")
        self.assertEqual(normalize_category("  Acute   Kidney Injury "), "acute kidney injury")

    def test_converts_fahrenheit_to_celsius(self):
        value, unit = normalize_unit("temperature", 98.6, "degF")
        self.assertAlmostEqual(value, 37.0, places=5)
        self.assertEqual(unit, "c")

    def test_patient_summary_uses_deterministic_six_hour_medians(self):
        stay = [
            (0, "HR", 80.0, "bpm"),
            (1, "Heart Rate", 100.0, "bpm"),
            (7, "HR", 70.0, "bpm"),
            (0, "gender", 1.0, None),
            (0, "age", 64.0, None),
            (0, "Diagnosis", " Sepsis ", None),
        ]
        sig = summarize_patient([stay], [(72, 0)], [0], 123)
        self.assertEqual(sig.gender, 1)
        self.assertEqual(sig.age, 64.0)
        self.assertEqual(sig.numeric[(0, "heart_rate", "bpm")], (90.0,))
        self.assertEqual(sig.numeric[(1, "heart_rate", "bpm")], (70.0,))
        self.assertEqual(sig.categories["diagnosis"], frozenset({"sepsis"}))

    def test_patient_summary_omits_non_core_numeric_features(self):
        stay = [(0, "HR", 80.0, "bpm"), (0, "Alarms On", 1.0, None)]
        sig = summarize_patient([stay], [(72, 0)], [0], 123)
        self.assertIn("heart_rate", sig.numeric_features)
        self.assertNotIn("alarms_on", sig.numeric_features)


def make_signature(
    subject_id, *, gender=1, age=64, mortality=(0,), los=(72,),
    categories=None, numerics=None,
):
    events = [(0, "gender", gender, None), (0, "age", age, None)]
    for family, tokens in (categories or {}).items():
        events.extend((0, family.title(), token, None) for token in tokens)
    for feature, value in (numerics or {}).items():
        events.append((0, feature, value, "u"))
    return summarize_patient([events], [(los[0], mortality[0])], [0], subject_id)


class CandidateGenerationTests(unittest.TestCase):
    def test_validates_aligned_schema_and_index_permutation(self):
        data = {"x": [[[]], [[]]], "y": [[(1, 0)], [(2, 1)]],
                "name": [10, 20], "offsets": [[0], [0]]}
        validate_dataset(data, [1, 0])
        with self.assertRaisesRegex(ValueError, "permutation"):
            validate_dataset(data, [0, 0])
        with self.assertRaisesRegex(ValueError, "aligned"):
            validate_dataset({**data, "y": data["y"][:1]}, [1, 0])

    def test_hard_fields_gate_gender_age_mortality_and_los(self):
        left = make_signature(1)
        self.assertTrue(hard_fields_compatible(left, make_signature(2)).compatible)
        self.assertFalse(hard_fields_compatible(left, make_signature(2, gender=0)).compatible)
        self.assertFalse(hard_fields_compatible(left, make_signature(2, age=67)).compatible)
        self.assertFalse(hard_fields_compatible(left, make_signature(2, mortality=(1,))).compatible)
        self.assertFalse(hard_fields_compatible(left, make_signature(2, los=(100,))).compatible)

    def test_missing_hard_evidence_is_compatible_but_incomplete(self):
        left = make_signature(1)
        right = make_signature(2, age=None)
        gate = hard_fields_compatible(left, right)
        self.assertTrue(gate.compatible)
        self.assertFalse(gate.complete)
        self.assertIn("age", gate.missing)

    def test_candidates_require_rare_category_anchor(self):
        rights = [
            make_signature(10, categories={"diagnosis": {"rare-a"}}),
            make_signature(11, numerics={"HR": 80, "RR": 20, "Glucose": 100}),
            make_signature(12, categories={"diagnosis": {"other"}}),
        ]
        index = build_anchor_index(rights, max_category_df=2)
        categorical_left = make_signature(1, categories={"diagnosis": {"rare-a"}})
        numeric_left = make_signature(2, numerics={"Heart Rate": 80, "Respiratory Rate": 20, "Glucose": 100})
        candidates = generate_candidates([categorical_left, numeric_left], index)
        self.assertEqual(candidates[0], {0})
        self.assertEqual(candidates[1], set())


class ScoringTests(unittest.TestCase):
    def test_scores_are_bounded_and_identical_pair_scores_high(self):
        left = make_signature(
            1,
            categories={"diagnosis": {"rare-a"}, "drug": {"rare-drug"}},
            numerics={"HR": 80, "RR": 20, "Glucose": 100},
        )
        right = make_signature(
            2,
            categories={"diagnosis": {"rare-a"}, "drug": {"rare-drug"}},
            numerics={"Heart Rate": 80, "Respiratory Rate": 20, "Glucose": 100},
        )
        score = score_pair(left, right, {"rare-a": 2.0, "rare-drug": 3.0}, {})
        for value in score.component_values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
        self.assertGreater(score.combined_score, 0.9)

    def test_weighted_jaccard_rewards_shared_rare_tokens(self):
        base = make_signature(1, categories={"diagnosis": {"common", "rare"}})
        rare = make_signature(2, categories={"diagnosis": {"rare", "other"}})
        common = make_signature(3, categories={"diagnosis": {"common", "other"}})
        weights = {"rare": 5.0, "common": 1.0, "other": 1.0}
        self.assertGreater(
            score_pair(base, rare, weights, {}).categorical_score,
            score_pair(base, common, weights, {}).categorical_score,
        )

    def test_numeric_score_drops_with_trajectory_difference(self):
        left = make_signature(1, numerics={"HR": 80, "RR": 20, "Glucose": 100})
        close = make_signature(2, numerics={"HR": 81, "RR": 20, "Glucose": 102})
        far = make_signature(3, numerics={"HR": 140, "RR": 40, "Glucose": 300})
        scales = {"heart_rate": 10, "respiratory_rate": 4, "glucose": 20}
        self.assertGreater(
            score_pair(left, close, {}, scales).numeric_score,
            score_pair(left, far, {}, scales).numeric_score,
        )

    def test_mutual_best_margin_and_complete_evidence_are_required(self):
        rows = [
            {"mimiciii_index": 0, "mimiciv_index": 10, "combined_score": .97,
             "categorical_score": .8, "numeric_score": .9, "coverage_score": .8,
             "hard_complete": True},
            {"mimiciii_index": 0, "mimiciv_index": 11, "combined_score": .80,
             "categorical_score": .7, "numeric_score": .8, "coverage_score": .8,
             "hard_complete": True},
            {"mimiciii_index": 1, "mimiciv_index": 12, "combined_score": .98,
             "categorical_score": .8, "numeric_score": .9, "coverage_score": .8,
             "hard_complete": False},
        ]
        rank_matches(rows)
        thresholds = calibrate_thresholds(rows, [.1, .2, .3])
        classify_matches(rows, thresholds)
        self.assertEqual(rows[0]["decision"], "high_confidence")
        self.assertNotEqual(rows[2]["decision"], "high_confidence")

    def test_ambiguous_tie_is_review_only(self):
        rows = [
            {"mimiciii_index": 0, "mimiciv_index": 10, "combined_score": .97,
             "categorical_score": .8, "numeric_score": .9, "coverage_score": .8,
             "hard_complete": True},
            {"mimiciii_index": 0, "mimiciv_index": 11, "combined_score": .96,
             "categorical_score": .8, "numeric_score": .9, "coverage_score": .8,
             "hard_complete": True},
        ]
        rank_matches(rows)
        classify_matches(rows, calibrate_thresholds(rows, [.1, .2]))
        self.assertTrue(all(row["decision"] == "review" for row in rows))


class ReportOnlyEndToEndTests(unittest.TestCase):
    def test_signature_cache_is_bound_to_source_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.pkl"
            source.write_bytes(b"source-v1")
            signature = make_signature(1)
            cache = root / "signatures.pkl"
            save_signature_cache(cache, [signature], {"patients": 1}, source)
            loaded, counts = load_signature_cache(cache, source)
            self.assertEqual(loaded, [signature])
            self.assertEqual(counts, {"patients": 1})
            source.write_bytes(b"source-v2")
            with self.assertRaisesRegex(ValueError, "source hash"):
                load_signature_cache(cache, source)

    def test_cli_cache_can_be_loaded_after_module_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "data.pkl"
            index = root / "index.pkl"
            cache = root / "cache.pkl"
            data = {"x": [[[(0, "gender", 1.0, None)]]], "y": [[(1, 0)]],
                    "name": [7], "offsets": [[0]]}
            source.write_bytes(pickle.dumps(data))
            index.write_bytes(pickle.dumps([0]))
            subprocess.run([
                sys.executable, "match_mimic_patients.py", "--prepare-cache", "mimiciii",
                "--pkl", str(source), "--index", str(index),
                "--signature-cache", str(cache),
            ], check=True, capture_output=True, text=True)
            signatures, _ = load_signature_cache(cache, source)
            self.assertEqual(signatures[0].subject_id, 7)

    def test_run_writes_reconciled_reports_without_patient_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {}
            for label, subject, feature in (("iii", 101, "HR"), ("iv", 201, "Heart Rate")):
                event_stay = [
                    (0, "gender", 1.0, None), (0, "age", 64.0, None),
                    (0, "Diagnosis", "rare diagnosis", None),
                    (0, "Drug", "rare drug", None),
                    (0, feature, 80.0, "bpm"),
                    (0, "RR" if label == "iii" else "Respiratory Rate", 20.0, "rpm"),
                    (0, "Glucose", 100.0, "mg/dl"),
                ]
                data = {"x": [[event_stay]], "y": [[(72, 0)]],
                        "name": [subject], "offsets": [[0]]}
                pkl_path = root / f"{label}.pkl"
                index_path = root / f"{label}_index.pkl"
                with pkl_path.open("wb") as handle:
                    pickle.dump(data, handle)
                with index_path.open("wb") as handle:
                    pickle.dump([0], handle)
                paths[label] = (pkl_path, index_path)
            before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                      for pair in paths.values() for path in pair}
            report_dir = root / "reports"
            summary = run_matching(
                paths["iii"][0], paths["iii"][1], paths["iv"][0], paths["iv"][1],
                report_dir,
            )
            with (report_dir / "all_candidate_matches.csv").open() as handle:
                all_rows = list(csv.DictReader(handle))
            with (report_dir / "high_confidence_matches.csv").open() as handle:
                high_rows = list(csv.DictReader(handle))
            disk_summary = json.loads((report_dir / "match_summary.json").read_text())
            self.assertEqual(len(all_rows), summary["counts"]["scored_pairs"])
            self.assertEqual(len(high_rows), summary["counts"]["proposed_exclusions"])
            self.assertEqual(disk_summary["counts"], summary["counts"])
            self.assertEqual(before, {path: hashlib.sha256(path.read_bytes()).hexdigest()
                                      for pair in paths.values() for path in pair})
            self.assertFalse(list(root.rglob("*non_overlap.pkl")))
            self.assertFalse(list(root.rglob("*.pth")))


if __name__ == "__main__":
    unittest.main()
