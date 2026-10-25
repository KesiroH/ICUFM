import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch


PRETRAIN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PRETRAIN_ROOT))

from finalize_pretrain_manifest import finalize_manifest, preflight
from cache_manifest import summarize_cache


def write_json(path, payload):
    Path(path).write_text(json.dumps(payload), encoding="utf-8")


class RunnerDryRunTests(unittest.TestCase):
    def test_emits_one_exact_four_gpu_joint_command(self):
        result = subprocess.run(
            ["bash", "run_mimiciii_mimiciv_non_overlap_336h.sh", "--dry-run"],
            cwd=PRETRAIN_ROOT,
            text=True,
            capture_output=True,
            check=True,
        )
        commands = [line for line in result.stdout.splitlines() if line.startswith("[DRY] env ")]
        self.assertEqual(len(commands), 1)
        command = commands[0]
        for expected in (
            "CUDA_VISIBLE_DEVICES=4,5,6,7",
            "--nproc_per_node=4",
            "--dataset mimiciii_mimiciv",
            "--window 336",
            "--lr 2e-4",
            "--cat_loss_weight 0.25",
            "--block_mask_ratio 0.25",
            "--cat_mask_ratio 0.25",
            "--augment_ratio 0.25",
            "--epochs 50",
            "--batch_size 32",
            "--seed 3407",
            "--early_stop_patience 10",
            "cache_splits_mimiciii_non_overlap_mimiciv_336h",
            "mimiciii_mimiciv_non_overlap_336h-v3-vocab.bin",
            "run-metrics.json",
        ):
            self.assertIn(expected, command)
        self.assertNotIn("eicu", command.lower())

    def test_formal_gpu_and_epoch_settings_ignore_environment_overrides(self):
        env = os.environ.copy()
        env.update({"GPUS": "0", "NPROC": "1", "EPOCHS": "1"})
        result = subprocess.run(
            ["bash", "run_mimiciii_mimiciv_non_overlap_336h.sh", "--dry-run"],
            cwd=PRETRAIN_ROOT, env=env, text=True, capture_output=True, check=True,
        )
        command = result.stdout.strip()
        self.assertIn("CUDA_VISIBLE_DEVICES=4,5,6,7", command)
        self.assertIn("--nproc_per_node=4", command)
        self.assertIn("--epochs 50", command)

    def test_preflight_failure_never_invokes_torchrun(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            marker = root / "torchrun-called"
            fake_python = root / "python"
            fake_python.write_text(
                "#!/bin/bash\n"
                "if [ \"${2:-}\" = preflight ]; then exit 17; fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            fake_python.chmod(0o755)
            fake_torchrun = root / "torchrun"
            fake_torchrun.write_text(
                f"#!/bin/bash\ntouch '{marker}'\n", encoding="utf-8"
            )
            fake_torchrun.chmod(0o755)
            source_vocab = root / "source-vocab.bin"
            source_vocab.write_bytes(b"vocab")

            env = os.environ.copy()
            env.update({
                "PYTHON_BIN": str(fake_python),
                "TORCHRUN_BIN": str(fake_torchrun),
                "DATASET_PROVENANCE": str(root / "dataset.json"),
                "CACHE_PROVENANCE": str(root / "cache.json"),
                "CACHE_DIR": str(root / "cache"),
                "SOURCE_VOCAB": str(source_vocab),
                "VOCAB_PATH": str(root / "vocab.bin"),
                "EXPORT_ROOT": str(root / "export"),
                "LOG_DIR": str(root / "log"),
            })
            result = subprocess.run(
                ["bash", "run_mimiciii_mimiciv_non_overlap_336h.sh"],
                cwd=PRETRAIN_ROOT, env=env, text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 17)
            self.assertFalse(marker.exists())


class FinalManifestTests(unittest.TestCase):
    def file_record(self, path):
        import hashlib

        path = Path(path)
        return {
            "path": str(path.resolve()),
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }

    def make_fixture(self, root):
        root = Path(root)
        log = root / "training.log"
        log.write_text(
            "2026-08-22 12:00:00 Training complete. Best val loss: 0.2000 "
            "(epoch 12, value 0.1800, cat 0.0800)\n",
            encoding="utf-8",
        )
        save_dir = root / "export"
        checkpoint = save_dir / "mimiciii_mimiciv" / "3407" / "checkpoint-best.pth"
        checkpoint.parent.mkdir(parents=True)
        torch.save({
            "model": {"weight": torch.ones(1)},
            "epoch": 12,
            "config": {
                "embed_size": 1024,
                "hidden_size": 256,
                "num_layers": 12,
                "num_heads": 8,
                "max_len": 1024,
                "dropout": 0.1,
            },
        }, checkpoint)
        metrics = root / "run-metrics.json"
        write_json(metrics, {
            "status": "complete",
            "configuration": {
                "requested_epochs": 50,
                "train_loader_steps_per_rank": 38,
                "world_size": 4,
                "batch_size_per_rank": 32,
            },
            "optimization": {
                "completed_epochs": 12,
                "optimizer_steps": 456,
                "processed_events": 789012,
            },
            "results": {
                "best_epoch": 12,
                "best_val_loss": 0.2,
                "best_value_loss": 0.18,
                "best_cat_loss": 0.08,
            },
        })
        derivative_pkl = root / "mimiciii.pkl"
        derivative_pkl.write_bytes(b"filtered-mimiciii")
        derivative_index = root / "mimiciii-index.pkl"
        derivative_index.write_bytes(b"filtered-index")
        mimiciv_pkl = root / "mimiciv.pkl"
        mimiciv_pkl.write_bytes(b"mimiciv")
        mimiciv_index = root / "mimiciv-index.pkl"
        mimiciv_index.write_bytes(b"mimiciv-index")
        dataset = root / "dataset.json"
        write_json(dataset, {
            "counts": {
                "source_patients": 38207,
                "removed_patients": 2594,
                "output_patients": 35613,
            },
            "table_counts": {
                "patients": 100971,
                "icu_stays": 144289,
                "events": 245641370,
                "window_hours": 336,
            },
            "dataset_counts": {
                "mimiciii": {"patients": 35613, "icu_stays": 49856, "events": 59746906},
                "mimiciv": {"patients": 65358, "icu_stays": 94433, "events": 185894464},
            },
            "inputs": {
                "mimiciv_pkl": self.file_record(mimiciv_pkl),
                "mimiciv_index": self.file_record(mimiciv_index),
            },
            "outputs": {
                "pkl": self.file_record(derivative_pkl),
                "index": self.file_record(derivative_index),
            },
        })
        mimiciii_cache = root / "mimiciii-cache.pth"
        torch.save([
            {"data": self.cache_items(48000000)},
            {"data": self.cache_items(5746906)},
            {"data": self.cache_items(6000000)},
        ], mimiciii_cache)
        mimiciv_cache = root / "mimiciv-cache.pth"
        torch.save([
            {"data": self.cache_items(148000000)},
            {"data": self.cache_items(18894464)},
            {"data": self.cache_items(19000000)},
        ], mimiciv_cache)
        m3_cache_record = summarize_cache(mimiciii_cache)
        m4_cache_record = summarize_cache(mimiciv_cache)
        mimiciii_build = root / "mimiciii-build.json"
        write_json(mimiciii_build, {
            "window_hours": 336,
            "max_length": 1024,
            "inputs": {
                "data_pkl": self.file_record(derivative_pkl),
                "data_index": self.file_record(derivative_index),
            },
            "cache": m3_cache_record,
        })
        cache = root / "cache.json"
        write_json(cache, {
            "schema_version": 1,
            "window_hours": 336,
            "max_length": 1024,
            "dataset_patients": 100971,
            "table_counts": {
                "patients": 100971, "icu_stays": 144289,
                "events": 245641370, "window_hours": 336,
            },
            "dataset_counts": {
                "mimiciii": {"patients": 35613, "icu_stays": 49856, "events": 59746906},
                "mimiciv": {"patients": 65358, "icu_stays": 94433, "events": 185894464},
            },
            "dataset_binding": {
                "mimiciii_pkl_sha256": self.file_record(derivative_pkl)["sha256"],
                "mimiciii_index_sha256": self.file_record(derivative_index)["sha256"],
                "mimiciv_pkl_sha256": self.file_record(mimiciv_pkl)["sha256"],
                "mimiciv_index_sha256": self.file_record(mimiciv_index)["sha256"],
            },
            "mimiciii_build_provenance_path": str(mimiciii_build),
            "caches": {"mimiciii": m3_cache_record, "mimiciv": m4_cache_record},
        })
        rc = root / "run.rc"
        rc.write_text("0\n", encoding="ascii")
        vocab = root / "vocab.bin"
        vocab.write_bytes(b"vocab")
        command = root / "command.json"
        write_json(command, {
            "command": [
                "env", "CUDA_VISIBLE_DEVICES=4,5,6,7", "torchrun",
                "--nproc_per_node=4", "--master_port=29841",
                "main_pretrain.py", "--dataset", "mimiciii_mimiciv",
                "--window", "336", "--lr", "2e-4",
                "--cat_loss_weight", "0.25", "--block_mask_ratio", "0.25",
                "--cat_mask_ratio", "0.25", "--augment_ratio", "0.25",
                "--epochs", "50", "--batch_size", "32",
                "--seed", "3407", "--early_stop_patience", "10",
                "--split_cache_dir", str(root), "--vocab_path", str(vocab),
                "--run_metrics_path", str(metrics), "--save_dir", str(save_dir),
            ],
            "started_epoch_seconds": 1000.0,
            "ended_epoch_seconds": 8200.0,
            "gpu_count": 4,
        })
        return {
            "log_path": log,
            "checkpoint_path": checkpoint,
            "metrics_path": metrics,
            "dataset_provenance_path": dataset,
            "cache_provenance_path": cache,
            "rc_path": rc,
            "vocab_path": vocab,
            "command_path": command,
            "output_path": root / "manifest.json",
        }

    def cache_items(self, events):
        full, remainder = divmod(events, 1024)
        items = [{"length": 1024}] * full
        if remainder:
            items.append({"length": remainder})
        return items

    def test_finalizes_complete_run_with_table_ready_values(self):
        with tempfile.TemporaryDirectory() as td:
            paths = self.make_fixture(td)
            manifest = finalize_manifest(**paths)
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["table"]["patients"], 100971)
            self.assertEqual(manifest["table"]["optimization_steps"], 456)
            self.assertEqual(manifest["table"]["events_processed_during_optimization"], 789012)
            self.assertEqual(manifest["table"]["independent_pretraining_runs"], 1)
            self.assertAlmostEqual(manifest["table"]["accelerator_hours"], 8.0)
            self.assertEqual(manifest["results"]["best_epoch"], 12)
            self.assertEqual(len(manifest["artifacts"]["checkpoint"]["sha256"]), 64)
            self.assertTrue(paths["output_path"].is_file())

    def test_refuses_nonzero_rc_incomplete_metrics_log_or_missing_checkpoint(self):
        mutations = (
            ("nonzero exit status", lambda p: p["rc_path"].write_text("1\n")),
            ("metrics are not complete", lambda p: write_json(p["metrics_path"], {"status": "running"})),
            ("Training complete", lambda p: p["log_path"].write_text("Epoch 1\n")),
            ("checkpoint does not exist", lambda p: p["checkpoint_path"].unlink()),
        )
        for message, mutate in mutations:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as td:
                paths = self.make_fixture(td)
                mutate(paths)
                with self.assertRaisesRegex((ValueError, FileNotFoundError), message):
                    finalize_manifest(**paths)
                self.assertFalse(paths["output_path"].exists())

    def test_preflight_rejects_cache_not_bound_to_derivative(self):
        mutations = (
            ("derivative pickle", self.break_cache_derivative_binding),
            ("derivative pickle", self.mutate_derivative_file),
            ("cache payload", self.forge_mimiciii_cache_payload),
        )
        for message, mutate in mutations:
            with self.subTest(mutation=mutate.__name__), tempfile.TemporaryDirectory() as td:
                paths = self.make_fixture(td)
                mutate(paths)
                with self.assertRaisesRegex(ValueError, message):
                    preflight(paths["dataset_provenance_path"], paths["cache_provenance_path"] )

    def test_refuses_corrupt_checkpoint_or_wrong_formal_command(self):
        mutations = (
            ("checkpoint", lambda p: p["checkpoint_path"].write_bytes(b"not-a-checkpoint")),
            ("checkpoint config", self.mutate_checkpoint_config),
            ("--epochs", lambda p: self.mutate_command(p["command_path"], "--epochs", "1")),
            ("--split_cache_dir", lambda p: self.mutate_command(
                p["command_path"], "--split_cache_dir", str(Path(p["cache_provenance_path"]).parent / "other")
            )),
            ("--vocab_path", lambda p: self.mutate_command(
                p["command_path"], "--vocab_path", str(Path(p["vocab_path"]).with_name("other-vocab.bin"))
            )),
            ("--run_metrics_path", lambda p: self.mutate_command(
                p["command_path"], "--run_metrics_path", str(Path(p["metrics_path"]).with_name("other-metrics.json"))
            )),
            ("--save_dir", lambda p: self.mutate_command(
                p["command_path"], "--save_dir", str(Path(p["checkpoint_path"]).parents[2] / "other")
            )),
        )
        for message, mutate in mutations:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as td:
                paths = self.make_fixture(td)
                mutate(paths)
                with self.assertRaisesRegex(ValueError, message):
                    finalize_manifest(**paths)
                self.assertFalse(paths["output_path"].exists())

    def test_finalizer_revalidates_provenance_after_training(self):
        with tempfile.TemporaryDirectory() as td:
            paths = self.make_fixture(td)
            self.break_cache_derivative_binding(paths)
            with self.assertRaisesRegex(ValueError, "derivative pickle"):
                finalize_manifest(**paths)
            self.assertFalse(paths["output_path"].exists())

    def mutate_command(self, path, option, value):
        payload = json.loads(Path(path).read_text())
        index = payload["command"].index(option)
        payload["command"][index + 1] = value
        write_json(path, payload)

    def break_cache_derivative_binding(self, paths):
        cache = json.loads(paths["cache_provenance_path"].read_text())
        cache["dataset_binding"]["mimiciii_pkl_sha256"] = "0" * 64
        write_json(paths["cache_provenance_path"], cache)

    def mutate_derivative_file(self, paths):
        dataset = json.loads(paths["dataset_provenance_path"].read_text())
        Path(dataset["outputs"]["pkl"]["path"]).write_bytes(b"changed")

    def mutate_checkpoint_config(self, paths):
        checkpoint = torch.load(paths["checkpoint_path"], map_location="cpu", weights_only=False)
        checkpoint["config"]["num_layers"] = 1
        torch.save(checkpoint, paths["checkpoint_path"])

    def forge_mimiciii_cache_payload(self, paths):
        cache = json.loads(paths["cache_provenance_path"].read_text())
        record = cache["caches"]["mimiciii"]
        Path(record["path"]).write_bytes(b"not-a-torch-cache")
        replacement = self.file_record(record["path"])
        record.update(replacement)
        build_path = Path(cache["mimiciii_build_provenance_path"])
        build = json.loads(build_path.read_text())
        build["cache"].update(replacement)
        write_json(build_path, build)
        write_json(paths["cache_provenance_path"], cache)


if __name__ == "__main__":
    unittest.main(verbosity=2)
