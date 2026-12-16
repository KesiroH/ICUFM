"""Dependency-free synthetic checks for the source supplement and CSV bridge."""
import ast
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mimic336_bridge_test", ROOT / "scripts/review/export_mimic_exclusions.py")
BRIDGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BRIDGE)


class SourceIsolationTests(unittest.TestCase):
    def test_component_members_match_the_source_inventory(self):
        component = ROOT / "source_components/mimic336"
        rows = (component / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(rows), 7)
        expected = {}
        for line in rows:
            digest, name = line.split("  ", 1)
            expected[name] = digest
            self.assertEqual(BRIDGE.sha256_file(component / name), digest, name)
        actual = {
            path.relative_to(component).as_posix()
            for path in component.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        }
        self.assertEqual(actual, set(expected) | {"SHA256SUMS"})
        manifest = json.loads((component / "SOURCE_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["files"]), 4)
        for row in manifest["files"]:
            self.assertEqual(row["sha256"], expected[row["path"]], row["path"])
            self.assertEqual(row["bytes"], (component / row["path"]).stat().st_size, row["path"])

    def test_retained_component_modules_do_not_collide_with_core_modules(self):
        component = ROOT / "source_components/mimic336"
        receipt = json.loads((ROOT / "INTEGRATION_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertEqual(len(receipt["source_overlap"]), 4)
        for row in receipt["source_overlap"]:
            self.assertTrue((component / row["component_path"]).is_file(), row["component_path"])
            if row["baseline_path_exists"]:
                self.assertEqual(BRIDGE.sha256_file(ROOT / row["component_path"]),
                                 row["baseline_sha256"], row["component_path"])
            else:
                self.assertFalse((ROOT / row["component_path"]).exists(), row["component_path"])


class ExclusionBridgeTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.paths = {}
        for key in BRIDGE.INPUT_KEYS:
            path = self.directory / (key + ".synthetic")
            path.write_text("synthetic non-clinical input " + key, encoding="utf-8")
            self.paths[key] = path
        self.rows = [dict(mimiciii_subject_id="synthetic-iii-" + str(i),
                          mimiciv_subject_id="synthetic-iv-" + str(i),
                          mimiciii_index=str(i), mimiciv_index=str(i),
                          decision="high_confidence") for i in range(2)]
        self.matches = self.directory / "high_confidence_matches.csv"
        self.summary_path = self.directory / "match_summary.json"
        self.summary = {"normalization_version": BRIDGE.NORMALIZATION_VERSION,
                        "mode": "report_only_no_patient_data_written",
                        "counts": {"proposed_exclusions": 2},
                        "inputs": {key: {"sha256": BRIDGE.sha256_file(path)}
                                   for key, path in self.paths.items()}}
        self.output = self.directory / "new-exclusions"
        self.write_inputs()

    def write_inputs(self):
        with self.matches.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        self.summary_path.write_text(json.dumps(self.summary), encoding="utf-8")

    def export(self, **kwargs):
        return BRIDGE.export_exclusions(self.matches, self.summary_path, self.paths,
                                        self.output, expected_count=2, **kwargs)

    def test_exports_byte_identical_pairs_and_original_reader_accepts_ids(self):
        result = self.export()
        self.assertEqual(result["excluded_patients"], 2)
        self.assertFalse(result["source_data_unpickled"])
        pairs = self.output / "mimiciii_excluded_2594_pairs.csv"
        self.assertEqual(pairs.read_bytes(), self.matches.read_bytes())
        # Execute the actual old pure-I/O reader without importing its heavy
        # training dependencies. Only the denominator is synthetic here.
        path = ROOT / "scripts/v3.0_public_split67736/prepare_v3.0.py"
        function = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                        if isinstance(node, ast.FunctionDef) and node.name == "read_exclusion_inputs")
        namespace = dict(REPO_ROOT=self.directory, EXCLUSION_COUNT=2, csv=csv,
                         EXCLUSION_LIST=pairs.with_name("mimiciii_excluded_2594_subject_ids.txt"),
                         EXCLUSION_PAIRS=pairs, sha256_file=BRIDGE.sha256_file)
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
        ids, hashes = namespace["read_exclusion_inputs"]()
        self.assertEqual(ids, {row["mimiciii_subject_id"] for row in self.rows})
        self.assertEqual(hashes["pairs_sha256"], BRIDGE.sha256_file(pairs))

    def test_default_preview_does_not_even_open_missing_inputs(self):
        command = [sys.executable, "-B", str(ROOT / "scripts/review/export_mimic_exclusions.py"),
                   "--matches", "missing.csv", "--match-summary", "missing.json",
                   "--output-dir", str(self.output)]
        for key in BRIDGE.INPUT_KEYS:
            command += ["--" + key.replace("_", "-"), "missing-input"]
        process = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertFalse(self.output.exists())

    def test_rejects_changed_source_input(self):
        self.paths["mimiciii_pkl"].write_text("changed synthetic bytes", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Source hash"):
            self.export()
        self.assertFalse(self.output.exists())

    def test_rejects_wrong_summary_count(self):
        self.summary["counts"]["proposed_exclusions"] = 3
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "count"):
            self.export()

    def test_rejects_wrong_csv_count(self):
        self.rows = self.rows[:1]
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "expected 2"):
            self.export()

    def test_rejects_duplicate_pairs(self):
        self.rows[1]["mimiciv_subject_id"] = self.rows[0]["mimiciv_subject_id"]
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.export()

    def test_rejects_review_only_rows(self):
        self.rows[1]["decision"] = "review"
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "high_confidence"):
            self.export()

    def test_rejects_blank_subject_identifier(self):
        self.rows[0]["mimiciii_subject_id"] = ""
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "identifier"):
            self.export()

    def test_rejects_negative_patient_index(self):
        self.rows[0]["mimiciii_index"] = "-1"
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "non-negative"):
            self.export()

    def test_rejects_wrong_normalization_version(self):
        self.summary["normalization_version"] = "unknown"
        self.write_inputs()
        with self.assertRaisesRegex(ValueError, "normalization"):
            self.export()

    def test_existing_outputs_are_never_replaced(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.export()
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_cli_count_is_not_relaxable(self):
        with self.assertRaisesRegex(ValueError, "count"):
            BRIDGE.export_exclusions(self.matches, self.summary_path, self.paths, self.output)


if __name__ == "__main__":
    unittest.main()
