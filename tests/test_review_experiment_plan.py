"""Use synthetic inputs to check the archived matrix, CLI contracts, partitions, and read-only defaults."""

import argparse
import ast
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("review_runner_test", ROOT / "scripts/review/run_experiment.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def arguments():
    values = dict(root=ROOT, output_root=None, qwen_model=None, renmin_data=None,
                  renmin_partitions=None, public_split_root=None, cache_root=None,
                  python=sys.executable, gpus="0,1,2,3", evaluate=False, checkpoint=None)
    for database in ("mimiciii", "mimiciv", "eicu"):
        values["cache_" + database] = None
        values["data_" + database] = None
    return argparse.Namespace(**values)


class TestReviewExperimentPlan(unittest.TestCase):
    def setUp(self):
        self.plan = RUNNER.load_plan(ROOT / "configs/experiment_plan.json")
        self.units = RUNNER.units_by_id(self.plan)

    def command(self, name, args=None):
        return RUNNER.build_command(self.units[name], self.plan, args or arguments())

    def test_exact_archived_matrix(self):
        self.assertEqual(len(self.plan["pretraining_units"]), 5)
        self.assertEqual(len(self.plan["downstream_units"]), 144)
        self.assertEqual(len(self.units), 154)
        self.assertTrue(all(unit["status"] == "archived_configuration"
                            for unit in self.plan["pretraining_units"] + self.plan["downstream_units"]))

    def test_all_pretraining_arms_share_current_seed_and_batch(self):
        for unit in self.plan["pretraining_units"]:
            command, _, _, _, caches = self.command(unit["unit_id"])
            self.assertEqual(command[command.index("--seed") + 1], "67736")
            self.assertEqual(command[command.index("--batch_size") + 1], "32")
            self.assertEqual(command[command.index("--reference_world_size") + 1], "4")
            self.assertGreaterEqual(len(caches), 1)
        args = arguments(); args.gpus = "0,1,2,3,4,5"
        with self.assertRaisesRegex(ValueError, "divide 128"):
            self.command("pretrain/semantic_grouped/all", args)

    def test_current_renmin_patient_folds_and_delayed_onvent(self):
        command, _, _, _, _ = self.command(
            "downstream/main/renmin/renmin_delayed_weaning_time/1%/ehrfm")
        self.assertIn("--delayed_onvent", command)
        self.assertEqual(command[command.index("--few_shot_ratio") + 1], "0.0125")
        self.assertTrue(Path(command[command.index("--renmin_partitions") + 1]).as_posix().endswith("renmin_patient3_v2/partitions.json"))

    def test_public_dedup_and_untimed_filter_paths(self):
        command, _, _, _, _ = self.command("downstream/main/public/mimiciii_mortality/gru")
        self.assertTrue(command[command.index("--data_path") + 1].endswith("dedup2594_no_untimed_icd.pkl"))
        self.assertIn("--public_patient_partitions", command)
        self.assertNotIn("--train", command)

    def test_public_dataset_time_origins(self):
        datasets = self.plan["public_datasets"]
        for name in ("mimiciii_mortality", "mimiciv_mortality"):
            with self.subTest(dataset=name):
                self.assertEqual(datasets[name]["time_origin"], "hospital_admission")
        self.assertEqual(datasets["eicu_mortality"]["time_origin"], "icu_admission")

    def test_icufm_env_takes_precedence_over_ehrfm_env(self):
        with patch.dict(os.environ, {"ICUFM_EMBED_MODEL_PATH": "/tmp/icufm-qwen",
                                     "EHRFM_EMBED_MODEL_PATH": "/tmp/ehrfm-qwen"}, clear=False):
            _, env, _, _, _ = self.command("pretrain/semantic_grouped/all")
            self.assertEqual(env["ICUFM_EMBED_MODEL_PATH"], str(Path("/tmp/icufm-qwen").resolve()))

    def test_every_generated_argument_exists_in_original_cli(self):
        for unit in self.units.values():
            command, _, _, _, _ = self.command(unit["unit_id"])
            entry = next(value for value in command if value.endswith(".py"))
            if not Path(entry).is_file():
                self.skipTest("Entry files have not been copied into the complete package; rerun CLI contracts after packaging")
            allowed = set()
            for node in ast.walk(ast.parse(Path(entry).read_text(encoding="utf-8"))):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                    allowed.update(arg.value for arg in node.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str))
            flags = {value for value in command[command.index(entry) + 1:] if value.startswith("--")}
            self.assertFalse(flags - allowed, (entry, flags - allowed))

    def test_default_only_prints_without_files_or_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            completed = subprocess.run([sys.executable, str(ROOT / "scripts/review/run_experiment.py"),
                "--root", temporary, "--config", str(ROOT / "configs/experiment_plan.json"),
                "--unit", "pretrain/semantic_grouped/all"], capture_output=True, text=True)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_evaluate_cannot_silently_start_pretraining(self):
        args = arguments(); args.evaluate = True
        with self.assertRaisesRegex(ValueError, "only for downstream"):
            self.command("pretrain/semantic_grouped/all", args)

    def test_run_input_guard_rejects_missing_data_and_existing_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                RUNNER.validate_inputs([("Synthetic input", root / "missing.pkl")], None, [])
            with self.assertRaises(FileExistsError):
                RUNNER.validate_inputs([], root, [])


if __name__ == "__main__":
    unittest.main()
