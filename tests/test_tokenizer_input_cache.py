"""Synthetic checks for input-bound hospital vocabularies and lazy cached-token encoding."""

import ast
import hashlib
import os
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import torch

from dataset.tokenizer import Tokenizer, _candidate_paths
from ehrfm_pretrain.dataset.tokenizer import _candidate_paths as _pretrain_candidate_paths
from main_finetune_renmin import (
    resolve_vocab_configuration, validate_initial_checkpoint_contract,
)


class TestHospitalVocabularyIdentity(unittest.TestCase):
    def test_same_filename_with_changed_input_gets_a_new_cache(self):
        with tempfile.TemporaryDirectory() as temporary, chdir(temporary):
            data = Path("synthetic.pkl")
            data.write_bytes(b"synthetic input one")
            first, source = resolve_vocab_configuration(
                "semantic", "renmin_mortality_time", str(data))
            self.assertIn(hashlib.sha256(data.read_bytes()).hexdigest(), first)
            self.assertEqual(source, "Qwen3-generated (on-the-fly)")
            Path(first).write_bytes(b"synthetic vocabulary")
            repeated, source = resolve_vocab_configuration(
                "semantic", "renmin_mortality_time", str(data))
            self.assertEqual(repeated, first)
            self.assertEqual(source, "pre-existing cached file")
            data.write_bytes(b"synthetic input two")
            second, _ = resolve_vocab_configuration(
                "semantic", "renmin_crrt_time", str(data))
            self.assertNotEqual(second, first)
            self.assertIn(hashlib.sha256(data.read_bytes()).hexdigest(), second)

    def test_identifier_and_public_paths_do_not_require_hospital_inputs(self):
        with tempfile.TemporaryDirectory() as temporary, chdir(temporary):
            self.assertEqual(resolve_vocab_configuration(
                "identifier", "renmin_mortality_time", "absent.pkl"), (None, None))
            path, source = resolve_vocab_configuration(
                "semantic", "mimiciii_mortality", "absent.pkl")
            self.assertEqual(path, os.path.join("vocab", "mimiciii_mortality-vocab.bin"))
            self.assertEqual(source, "none (will fail)")

    def test_explicit_vocabulary_path_is_preserved(self):
        path, source = resolve_vocab_configuration(
            "semantic", "renmin_mortality_time", "absent.pkl", "custom.bin")
        self.assertEqual(path, "custom.bin")
        self.assertIn(source, ("pre-existing cached file", "Qwen3-generated (on-the-fly)"))


class TestCachedTokenizer(unittest.TestCase):
    def test_cached_token_does_not_load_model_and_new_token_uses_configured_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            vocabulary = Path(temporary) / "vocabulary.bin"
            original = torch.tensor([1.0, 2.0, 3.0])
            torch.save({"existing": original}, vocabulary)
            with patch("dataset.tokenizer._resolve_embedding_model_path",
                       return_value="synthetic-model") as resolve, \
                    patch("dataset.tokenizer.Qwen3Embedding") as embedding:
                embedding.return_value.encode.return_value = torch.tensor([[4.0, 5.0, 6.0]])
                tokenizer = Tokenizer(vocab_path=str(vocabulary), model_path="configured-model")
                resolve.assert_called_once_with("configured-model")
                torch.testing.assert_close(tokenizer.encode("existing")[0], original)
                embedding.assert_not_called()
                added = tokenizer.encode("new-token")[0]
                embedding.assert_called_once_with("synthetic-model")
                embedding.return_value.encode.assert_called_once_with(["new-token"])
                torch.testing.assert_close(added, torch.tensor([4.0, 5.0, 6.0]))
                tokenizer._flush_cache()
                saved = torch.load(vocabulary, map_location="cpu", weights_only=False)
                self.assertEqual(set(saved), {"existing", "new-token"})
                torch.testing.assert_close(saved["existing"], original)

    def test_icufm_embed_model_env_takes_precedence_with_ehrfm_fallback(self):
        for fn in (_candidate_paths, _pretrain_candidate_paths):
            with patch.dict(os.environ, {"ICUFM_EMBED_MODEL_PATH": "/tmp/icufm-qwen",
                                         "EHRFM_EMBED_MODEL_PATH": "/tmp/ehrfm-qwen"}, clear=False):
                self.assertEqual(fn()[0], Path("/tmp/icufm-qwen"))
            env = {k: v for k, v in os.environ.items() if k != "ICUFM_EMBED_MODEL_PATH"}
            env["EHRFM_EMBED_MODEL_PATH"] = "/tmp/ehrfm-qwen"
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(fn()[0], Path("/tmp/ehrfm-qwen"))


class TestHospitalCheckpointInitialization(unittest.TestCase):
    def setUp(self):
        self.expected = {"protocol": "v3_patient3_hospital_mortality_v2",
                         "data_sha256": "synthetic-input", "few_shot_ratio": 1.0}

    def test_pretraining_backbone_without_classification_contract_is_allowed(self):
        checkpoint = {"model": {"bert.weight": torch.zeros(1),
                                "mlm_head.weight": torch.zeros(1)},
                      "args": {"dataset": "mimiciii_mortality"}}
        validate_initial_checkpoint_contract(checkpoint, self.expected)

    def test_classification_weights_require_current_hospital_contract(self):
        for key in ("classification_head.weight", "module.classification_head.weight",
                    "classifier.weight"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_initial_checkpoint_contract({"model": {key: torch.zeros(1)}}, self.expected)
        for checkpoint in ({"model": {}, "args": {"dataset": "renmin_mortality_time"}},
                           {"model": {}, "renmin_split_contract": {"protocol": "different"}}):
            with self.subTest(checkpoint=checkpoint), self.assertRaises(ValueError):
                validate_initial_checkpoint_contract(checkpoint, self.expected)

    def test_matching_hospital_contract_is_allowed(self):
        validate_initial_checkpoint_contract(
            {"model": {"classification_head.weight": torch.zeros(1)},
             "renmin_split_contract": dict(self.expected)}, self.expected)

    def test_public_initialization_is_unchanged(self):
        validate_initial_checkpoint_contract(
            {"model": {"classification_head.weight": torch.zeros(1)}}, None)

    def test_training_load_invokes_contract_validation(self):
        path = Path(__file__).resolve().parents[1] / "main_finetune_renmin.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        branch = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                      and ast.unparse(node.test) == "args.train is not None"
                      and isinstance(node.body[0], ast.Assign)
                      and isinstance(node.body[0].value, ast.Call)
                      and ast.unparse(node.body[0].value.func) == "torch.load")
        self.assertIsInstance(branch.body[0], ast.Assign)
        guard = branch.body[1]
        self.assertIsInstance(guard, ast.Expr)
        self.assertEqual(guard.value.func.id, "validate_initial_checkpoint_contract")


if __name__ == "__main__":
    unittest.main()
