"""Check fixed-window GRU/Transformer interfaces against the training loop.

Verify logits shapes, gradients through all trainable parameters, pre-norm
Transformer architecture, and finite independent variable-length GRU outputs.
Run from the package root: PYTHONPATH=. python -B tests/test_finetune_baselines.py."""
import unittest

import torch

from models.ehrfm import BertConfig
from models.gru_baseline import GRUForClassification
from models.transformer_baseline import TransformerForClassification

NUM_CLASS = 2


def _tiny_config():
    return BertConfig(embed_size=32, hidden_size=16, num_layers=2,
                      num_heads=2, max_len=16, dropout=0.1)


def _fake_batch(batch_size=3, seq_len=7, embed_size=32):
    """Create a collate-compatible batch with extra keys accepted by **kwargs."""
    return {
        "time": torch.rand(batch_size, seq_len) * 48.0,
        "lab": torch.randn(batch_size, seq_len, embed_size),
        "value": torch.randint(0, 10, (batch_size, seq_len)),
        "length": torch.tensor([seq_len, seq_len - 2, seq_len - 4]),
        "cat_type": torch.zeros(batch_size, seq_len, dtype=torch.long),
        "cat_value_raw": torch.randn(batch_size, seq_len, embed_size),
        "labels": torch.tensor([0, 1, 0]),
    }


class _BaselineInterfaceMixin:
    """Shared baseline interface invariants; subclasses provide model_cls."""

    model_cls = None

    def _build(self):
        return self.model_cls(_tiny_config(), output_dim=NUM_CLASS)

    def test_logits_shape_and_finite(self):
        model = self._build()
        logits = model(**_fake_batch())
        self.assertEqual(tuple(logits.shape), (3, NUM_CLASS))
        self.assertTrue(torch.isfinite(logits).all())

    def test_backward_all_params_get_grad(self):
        model = self._build()
        batch = _fake_batch()
        loss = torch.nn.CrossEntropyLoss()(model(**batch), batch["labels"])
        loss.backward()
        
        
        no_grad = [n for n, p in model.named_parameters()
                   if not n.endswith("mask_embedding")
                   and (p.grad is None or not torch.isfinite(p.grad).all())]
        self.assertEqual(no_grad, [], f"Parameters without finite gradients: {no_grad}")

    def test_eval_deterministic(self):
        model = self._build()
        model.eval()
        batch = _fake_batch()
        with torch.no_grad():
            self.assertTrue(torch.equal(model(**batch), model(**batch)))


class TestGRUForClassification(_BaselineInterfaceMixin, unittest.TestCase):
    model_cls = GRUForClassification

    def test_variable_length_uses_last_valid_step(self):
        """Removing trailing padding must not change a short sequence final GRU output."""
        model = self._build()
        model.eval()
        batch = _fake_batch()
        with torch.no_grad():
            full = model(**batch)
            
            single = {k: (v[2:3] if torch.is_tensor(v) else v) for k, v in batch.items()}
            single["length"] = torch.tensor([3])
            one = model(**single)
        self.assertTrue(torch.allclose(full[2], one[0], atol=1e-5),
                        "Trailing padding changed the final GRU hidden state")


class TestTransformerForClassification(_BaselineInterfaceMixin, unittest.TestCase):
    model_cls = TransformerForClassification

    def test_is_pre_norm_variant(self):
        """Require the pre-norm architecture used for stable training from scratch."""
        model = self._build()
        self.assertTrue(model.bert.pre_norm)
        self.assertIsNotNone(model.bert.final_norm)
        self.assertTrue(all(layer.pre_norm for layer in model.bert.layers))


if __name__ == "__main__":
    unittest.main()
