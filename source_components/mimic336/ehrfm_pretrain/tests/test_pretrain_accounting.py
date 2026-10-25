import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch


PRETRAIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PRETRAIN_ROOT))

from pretrain_accounting import (
    TrainingCounters,
    build_run_metrics,
    resolve_vocab_path,
    write_run_metrics,
)


class VocabularyPathTests(unittest.TestCase):
    def test_uses_legacy_default_without_override(self):
        self.assertEqual(
            resolve_vocab_path("mimiciii_mimiciv", None),
            "vocab/mimiciii_mimiciv-v3-vocab.bin",
        )

    def test_preserves_explicit_override(self):
        override = "vocab/mimiciii_mimiciv_non_overlap_336h-v3-vocab.bin"
        self.assertEqual(resolve_vocab_path("mimiciii_mimiciv", override), override)


class TrainingCounterTests(unittest.TestCase):
    def test_counts_optimizer_batch_once_and_excludes_padding(self):
        counters = TrainingCounters()
        counters.observe_batch(torch.tensor([4, 2, 1]))
        counters.observe_batch(torch.tensor([3, 2]))
        self.assertEqual(counters.optimizer_steps, 2)
        self.assertEqual(counters.local_epoch_events, 12)

    def test_accumulates_global_events_at_completed_epoch_boundaries(self):
        counters = TrainingCounters()
        counters.observe_batch(torch.tensor([4, 2]))
        counters.complete_epoch(global_processed_events=24)
        counters.observe_batch(torch.tensor([3]))
        counters.complete_epoch(global_processed_events=12)
        self.assertEqual(counters.optimizer_steps, 2)
        self.assertEqual(counters.processed_events, 36)
        self.assertEqual(counters.completed_epochs, 2)
        self.assertEqual(counters.local_epoch_events, 0)

    def test_manifest_does_not_multiply_steps_by_world_size(self):
        counters = TrainingCounters(
            optimizer_steps=321, processed_events=9876, completed_epochs=7
        )
        metrics = build_run_metrics(
            counters=counters,
            requested_epochs=50,
            train_loader_steps=46,
            world_size=4,
            batch_size=32,
            status="running",
        )
        self.assertEqual(metrics["optimization"]["optimizer_steps"], 321)
        self.assertEqual(metrics["optimization"]["processed_events"], 9876)
        self.assertEqual(metrics["optimization"]["completed_epochs"], 7)
        self.assertIn("not multiplied by world size", metrics["definitions"]["optimizer_steps"])

    def test_atomically_writes_metrics(self):
        counters = TrainingCounters(optimizer_steps=2, processed_events=10, completed_epochs=1)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "run-metrics.json"
            payload = build_run_metrics(
                counters=counters, requested_epochs=1, train_loader_steps=2,
                world_size=4, batch_size=32, status="complete",
                results={"best_epoch": 1},
            )
            write_run_metrics(path, payload)
            with path.open(encoding="utf-8") as handle:
                saved = json.load(handle)
            self.assertEqual(saved["status"], "complete")
            self.assertEqual(saved["results"]["best_epoch"], 1)
            self.assertFalse(list(Path(td).glob("*.tmp.*")))


class MainPretrainOptionsTests(unittest.TestCase):
    def test_help_exposes_vocab_and_run_metrics_paths(self):
        result = subprocess.run(
            [sys.executable, "main_pretrain.py", "--help"],
            cwd=PRETRAIN_ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertIn("--vocab_path", result.stdout)
        self.assertIn("--run_metrics_path", result.stdout)

    def test_main_source_does_not_require_path_conversion_for_metrics(self):
        source = (PRETRAIN_ROOT / "main_pretrain.py").read_text(encoding="utf-8")
        self.assertIn("metrics_path = args.run_metrics_path", source)
        self.assertNotIn("Path(args.run_metrics_path)", source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
