"""Synthetic regression tests for logistic-regression/MLP count baselines.

Cover training-only preprocessing, NaN/zero-variance handling, probability shape
and range, deterministic seeds, separable signals, saved files/parameters,
single-class behavior, and best-validation MLP restoration. From the package
root run: PYTHONPATH=. python -B tests/test_classicml_baselines.py."""
import json
import os
import tempfile
import unittest

import numpy as np

from models.count_features import CountFeatureExtractor
from models.logreg_baseline import DEFAULT_LOGREG_PARAMS, LogRegBaseline
from models.mlp_baseline import DEFAULT_MLP_PARAMS, MLPBaseline
from models.tabular_features import (
    MedianScalerPreprocessor,
)


def _synthetic_dataset(n=120, seed=0):
    """Create separable synthetic data with higher heart rates and more dopamine in positive samples."""
    # Retain source-compatible synthetic tokens; English meanings are in docs/CHINESE_SCHEMA.md.
    rng = np.random.default_rng(seed)
    x, y = [], []
    for _ in range(n):
        pos = rng.random() < 0.3
        hr = rng.normal(110 if pos else 80, 5, size=5)
        quads = [(float(t), "心率", float(v), "次/分") for t, v in enumerate(hr)]
        if pos or rng.random() < 0.2:
            quads.append((0.0, "药物", "多巴胺", None))
        if rng.random() < 0.5:
            quads.append((0.0, "白细胞", float(rng.normal(8, 2)), "10^9/L"))
        x.append(quads)
        y.append(int(pos))
    return x, y




class TestMedianScalerPreprocessor(unittest.TestCase):

    def test_fill_and_standardize(self):
        mat = np.array([[1.0, np.nan], [3.0, 4.0], [5.0, np.nan]],
                       dtype=np.float32)
        pp = MedianScalerPreprocessor()
        out = pp.fit_transform(mat)
        self.assertFalse(np.isnan(out).any())
        
        np.testing.assert_allclose(pp.medians_, [3.0, 4.0])
        
        out2 = pp.transform(np.array([[3.0, 4.0]], dtype=np.float32))
        np.testing.assert_allclose(out2, [[0.0, 0.0]], atol=1e-6)

    def test_all_nan_column_falls_back_to_zero(self):
        mat = np.array([[1.0, np.nan], [2.0, np.nan]], dtype=np.float32)
        pp = MedianScalerPreprocessor()
        out = pp.fit_transform(mat)
        self.assertFalse(np.isnan(out).any())
        self.assertEqual(pp.medians_[1], 0.0)
        
        np.testing.assert_allclose(out[:, 1], [0.0, 0.0])

    def test_transform_before_fit_raises(self):
        pp = MedianScalerPreprocessor()
        with self.assertRaises(RuntimeError):
            pp.transform(np.zeros((2, 2), dtype=np.float32))


class TestHospitalClassicLabelSchema(unittest.TestCase):
    def test_task_indices_follow_three_label_schema(self):
        from main_classicml_renmin import DATASET_LABEL_INDEX
        self.assertEqual(
            [DATASET_LABEL_INDEX[key] for key in (
                "renmin_mortality_time", "renmin_crrt_time",
                "renmin_delayed_weaning_time")],
            [0, 1, 2])
        self.assertEqual(DATASET_LABEL_INDEX["mimiciii_mortality"], 0)
        self.assertEqual(DATASET_LABEL_INDEX["mimiciv_mortality"], 0)
        self.assertEqual(DATASET_LABEL_INDEX["eicu_mortality"], 0)

    def test_delayed_onvent_replacement_retains_three_columns(self):
        from main_classicml_renmin import _with_delayed_onvent_labels
        original = [[1, 0, 0], [0, 1, 1], [1, 1, 1]]
        current = _with_delayed_onvent_labels(original, {0: 1, 1: 0})
        self.assertEqual(current, [[1, 0, 1], [0, 1, 0], [1, 1, 0]])
        self.assertEqual(original, [[1, 0, 0], [0, 1, 1], [1, 1, 1]])
        self.assertTrue(all(len(row) == 3 for row in current))

    def test_delayed_onvent_replacement_rejects_four_columns(self):
        from main_classicml_renmin import _with_delayed_onvent_labels
        with self.assertRaisesRegex(ValueError, "exactly three columns"):
            _with_delayed_onvent_labels([[1, 0, 0, 1]], {0: 1})

    def test_delayed_onvent_replacement_rejects_nonbinary_override(self):
        from main_classicml_renmin import _with_delayed_onvent_labels
        with self.assertRaisesRegex(ValueError, "binary"):
            _with_delayed_onvent_labels([[1, 0, 0]], {0: 2})


class _ModelTestBase:
    """Shared LR/MLP assertions; subclasses provide make_model and model_file."""

    model_file = None

    def make_model(self, seed=3407):
        raise NotImplementedError

    def test_fit_predict_deterministic_and_learns(self):
        x, y = _synthetic_dataset(n=160, seed=2)
        x_tr, y_tr = x[:100], y[:100]
        x_va, y_va = x[100:130], y[100:130]
        x_te = x[130:]
        m1 = self.make_model().fit(x_tr, y_tr, x_va, y_va)
        m2 = self.make_model().fit(x_tr, y_tr, x_va, y_va)
        p1 = m1.predict_proba(x_te)
        p2 = m2.predict_proba(x_te)
        self.assertEqual(p1.shape, (len(x_te),))
        self.assertTrue(np.all(p1 >= 0) and np.all(p1 <= 1))
        self.assertTrue(np.all(np.isfinite(p1)))   
        np.testing.assert_array_equal(p1, p2)      
        
        pos = [i - 130 for i in range(130, 160) if y[i] == 1]
        neg = [i - 130 for i in range(130, 160) if y[i] == 0]
        self.assertGreater(p1[pos].mean(), p1[neg].mean())

    def test_predict_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            self.make_model().predict_proba([[]])

    def test_single_class_train_degrades_to_constant(self):
        x, _ = _synthetic_dataset(n=40, seed=7)
        m = self.make_model().fit(x, [0] * 40)
        p = m.predict_proba(x[:5])
        np.testing.assert_allclose(p, np.zeros(5))

    def test_save_writes_three_files(self):
        x, y = _synthetic_dataset(n=100, seed=4)
        m = self.make_model().fit(x[:80], y[:80])
        with tempfile.TemporaryDirectory() as d:
            m.save(d)
            for fname in (self.model_file, "feature_names.json", "params.json"):
                self.assertTrue(os.path.exists(os.path.join(d, fname)), fname)
            with open(os.path.join(d, "params.json")) as f:
                params = json.load(f)
            self.assertEqual(params["seed"], 3407)
            self.assertIn("preprocessing", params)
            self.assertGreater(params["n_features"], 0)


class TestLogRegBaseline(_ModelTestBase, unittest.TestCase):

    model_file = "logreg_model.pkl"

    def make_model(self, seed=3407):
        return LogRegBaseline(seed=seed, min_support=2, extractor=CountFeatureExtractor({}, min_support=2))

    def test_params_documented(self):
        for key in ("solver", "C", "max_iter", "class_weight"):
            self.assertIn(key, DEFAULT_LOGREG_PARAMS)
        self.assertEqual(DEFAULT_LOGREG_PARAMS["solver"], "lbfgs")
        self.assertIsNone(DEFAULT_LOGREG_PARAMS["class_weight"])

    def test_fit_without_val_also_works(self):
        x, y = _synthetic_dataset(n=100, seed=3)
        m = self.make_model().fit(x[:80], y[:80])   
        p = m.predict_proba(x[80:])
        self.assertEqual(p.shape, (20,))


class TestMLPBaseline(_ModelTestBase, unittest.TestCase):

    model_file = "mlp_model.pkl"

    def make_model(self, seed=3407):
        params = dict(DEFAULT_MLP_PARAMS)
        params["hidden_layer_sizes"] = (32,)       
        return MLPBaseline(params=params, seed=seed, max_epochs=30,
                           early_stopping_patience=5, min_support=2,
                           extractor=CountFeatureExtractor({}, min_support=2))

    def test_params_documented(self):
        for key in ("hidden_layer_sizes", "activation", "solver",
                    "learning_rate_init", "alpha", "batch_size"):
            self.assertIn(key, DEFAULT_MLP_PARAMS)
        self.assertEqual(DEFAULT_MLP_PARAMS["activation"], "relu")
        self.assertEqual(DEFAULT_MLP_PARAMS["solver"], "adam")

    def test_early_stopping_restores_best_val_auprc(self):
        from sklearn.metrics import average_precision_score
        x, y = _synthetic_dataset(n=160, seed=5)
        m = self.make_model().fit(x[:100], y[:100], x[100:130], y[100:130])
        
        
        self.assertLessEqual(len(m.val_auprc_curve_), 30)
        self.assertIsNotNone(m.best_epoch_)
        p_va = m.predict_proba(x[100:130])
        auprc = average_precision_score(y[100:130], p_va)
        self.assertAlmostEqual(auprc, max(m.val_auprc_curve_), places=6)

    def test_fit_without_val_trains_full_epochs(self):
        x, y = _synthetic_dataset(n=100, seed=6)
        m = self.make_model().fit(x[:80], y[:80])
        self.assertEqual(m.val_auprc_curve_, [])   
        self.assertIsNone(m.best_epoch_)
        p = m.predict_proba(x[80:])
        self.assertEqual(p.shape, (20,))


if __name__ == "__main__":
    unittest.main()
