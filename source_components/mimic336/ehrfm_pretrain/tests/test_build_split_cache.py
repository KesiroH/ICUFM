import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch


PRETRAIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PRETRAIN_ROOT))

from cache_manifest import (
    build_joint_cache_provenance,
    prepare_data_dir,
    summarize_cache,
)


class ExplicitCacheInputTests(unittest.TestCase):
    def test_prepares_loader_directory_with_explicit_read_only_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source_pkl = root / "mimic3_336h_non_overlap.pkl"
            source_index = root / "mimic3_data_index_non_overlap.pkl"
            source_pkl.write_bytes(b"pkl")
            source_index.write_bytes(b"index")
            prepared = prepare_data_dir(source_pkl, source_index, root / "inputs")

            quad_link = prepared / "quads_data_v3.pkl"
            index_link = prepared / "data_index.pkl"
            self.assertTrue(quad_link.is_symlink())
            self.assertTrue(index_link.is_symlink())
            self.assertEqual(quad_link.resolve(), source_pkl.resolve())
            self.assertEqual(index_link.resolve(), source_index.resolve())

    def test_requires_both_explicit_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "source.pkl"
            source.write_bytes(b"x")
            with self.assertRaisesRegex(ValueError, "must be supplied together"):
                prepare_data_dir(source, None, root / "inputs")
            with self.assertRaisesRegex(ValueError, "must be supplied together"):
                prepare_data_dir(None, source, root / "inputs")

    def test_cli_help_exposes_explicit_inputs_and_provenance(self):
        result = subprocess.run(
            [sys.executable, "build_split_cache.py", "--help"],
            cwd=PRETRAIN_ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("--data_pkl", result.stdout)
        self.assertIn("--data_index", result.stdout)
        self.assertIn("--provenance_path", result.stdout)


class CacheSummaryTests(unittest.TestCase):
    def test_builds_joint_provenance_from_two_valid_cache_records(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            records = {}
            for name, lengths in (("mimiciii", [4, 2, 1]), ("mimiciv", [5, 3, 2])):
                path = root / f"{name}.pth"
                torch.save([
                    {"data": [{"length": lengths[0]}]},
                    {"data": [{"length": lengths[1]}]},
                    {"data": [{"length": lengths[2]}]},
                ], path)
                records[name] = summarize_cache(path)
            provenance = build_joint_cache_provenance(
                mimiciii=records["mimiciii"],
                mimiciv=records["mimiciv"],
                dataset_provenance={"table_counts": {"patients": 100971}},
                window=336,
                max_len=1024,
            )
            self.assertEqual(set(provenance["caches"]), {"mimiciii", "mimiciv"})
            self.assertEqual(provenance["total_train_samples"], 2)
            self.assertEqual(provenance["total_train_events"], 9)
            self.assertEqual(provenance["dataset_patients"], 100971)

    def test_summarizes_sample_and_non_padding_event_counts_per_split(self):
        with tempfile.TemporaryDirectory() as td:
            cache_path = Path(td) / "cache.pth"
            payload = []
            for lengths in ([4, 2], [3], [1, 5, 2]):
                payload.append({
                    "data": [{"length": length} for length in lengths],
                    "pretrain": True,
                    "max_length": 8,
                    "lab_strings": [],
                    "cat_strings": [],
                })
            torch.save(payload, cache_path)

            summary = summarize_cache(cache_path)

            self.assertEqual(summary["splits"]["train"]["samples"], 2)
            self.assertEqual(summary["splits"]["train"]["events"], 6)
            self.assertEqual(summary["splits"]["validation"]["min_length"], 3)
            self.assertEqual(summary["splits"]["test"]["max_length"], 5)
            self.assertEqual(summary["total_samples"], 6)
            self.assertEqual(summary["total_events"], 17)
            self.assertEqual(summary["bytes"], cache_path.stat().st_size)
            self.assertEqual(len(summary["sha256"]), 64)

    def test_rejects_malformed_or_empty_cache(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            malformed = root / "malformed.pth"
            torch.save([{"data": []}], malformed)
            with self.assertRaisesRegex(ValueError, "exactly three splits"):
                summarize_cache(malformed)

            empty = root / "empty.pth"
            torch.save([
                {"data": []},
                {"data": [{"length": 1}]},
                {"data": [{"length": 1}]},
            ], empty)
            with self.assertRaisesRegex(ValueError, "train split is empty"):
                summarize_cache(empty)


if __name__ == "__main__":
    unittest.main(verbosity=2)
