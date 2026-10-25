"""Check full-window cleaning of ICD tokens without source timestamps."""

import importlib.util
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/v3.0_public_split67736/clean_untimed_icd.py"
SPEC = importlib.util.spec_from_file_location("clean_untimed_icd_test", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class TestUntimedIcdFilter(unittest.TestCase):
    def _write_data(self, root, events):
        source = root / "source.pkl"
        payload = {
            "x": [[events]], "y": [[(72, 0)]], "name": ["p1"],
            "offsets": [[0]], "metadata": {"source": "test"},
        }
        with source.open("wb") as handle:
            pickle.dump(payload, handle)
        return source, payload

    def test_removes_only_configured_zero_time_features(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, original = self._write_data(root, [
                (0, "Diagnosis", "late code", None),
                (0, "Procedure", "untimed procedure", None),
                (1, "Drug", "timed drug", None),
                (2, "Heart Rate", 80.0, "bpm"),
            ])
            destination = root / "clean.pkl"
            rule = {
                "source": source.relative_to(root),
                "destination": destination.relative_to(root),
                "features": frozenset(("Diagnosis", "Procedure")),
                "expected_removed": 2,
            }
            with patch.object(MODULE, "REPO_ROOT", root), \
                    patch.dict(MODULE.RULES, {"mimiciii": rule}, clear=True):
                manifest = MODULE.clean_database("mimiciii")
            with destination.open("rb") as handle:
                cleaned = pickle.load(handle)
            self.assertEqual(cleaned["x"][0][0], original["x"][0][0][2:])
            self.assertEqual(cleaned["y"], original["y"])
            self.assertEqual(cleaned["name"], original["name"])
            self.assertEqual(manifest["removed_events"], 2)
            self.assertEqual(manifest["remaining_forbidden_events"], 0)
            self.assertEqual(
                json.loads(destination.with_suffix(".manifest.json").read_text())[
                    "output_sha256"
                ],
                MODULE.sha256_file(destination),
            )

    def test_rejects_configured_feature_with_nonzero_time(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, _ = self._write_data(root, [
                (3, "Diagnosis", "timed diagnosis", None),
                (2, "Heart Rate", 80.0, "bpm"),
            ])
            rule = {
                "source": source.relative_to(root),
                "destination": Path("clean.pkl"),
                "features": frozenset(("Diagnosis",)),
                "expected_removed": 1,
            }
            with patch.object(MODULE, "REPO_ROOT", root), \
                    patch.dict(MODULE.RULES, {"mimiciv": rule}, clear=True):
                with self.assertRaisesRegex(ValueError, "nonzero time"):
                    MODULE.clean_database("mimiciv")
            self.assertFalse((root / "clean.pkl").exists())


if __name__ == "__main__":
    unittest.main()
