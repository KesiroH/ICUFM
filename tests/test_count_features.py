"""Synthetic regression tests for EHRFM-aligned count features.

Cover bin counts, support filtering, invalid numerical inputs, event/category
and global columns, no-NaN matrices, and LR/MLP fit/predict integration. Original
Chinese fixture tokens deliberately test source-compatible category handling.
Run from the package root: PYTHONPATH=. python -B tests/test_count_features.py."""
import importlib.util
import unittest

import numpy as np



if importlib.util.find_spec("torch") is None:
    import sys
    import types
    for _mod in ("torch", "torch.distributed", "torch.nn", "torch.nn.functional",
                 "torch.utils", "torch.utils.data", "torch.nn.utils",
                 "torch.nn.utils.rnn"):
        sys.modules[_mod] = types.ModuleType(_mod)
    sys.modules["torch"].Tensor = type("Tensor", (), {})
    sys.modules["torch.utils.data"].Dataset = type("Dataset", (), {})
    sys.modules["torch.nn.utils.rnn"].pad_sequence = None

from dataset.dataloader import get_lab_bin_funcs
from models.count_features import N_BINS, CountFeatureExtractor
from models.logreg_baseline import LogRegBaseline
from models.mlp_baseline import MLPBaseline


def _make_quads():
    """Create hand-written numerical and categorical test events."""
    # These source-compatible tokens are synthetic; see docs/CHINESE_SCHEMA.md.
    return [
        (0.0, "心率", 80.0, "次/分"),
        (1.0, "心率", 90.0, "次/分"),
        (2.0, "心率", "bad", "次/分"),      
        (0.5, "白细胞", 5.0, "10^9/L"),
        (3.0, "手术", "阑尾切除", None),      
        (4.0, "药物", "多巴胺", None),
        (5.0, "药物", "多巴胺", None),
    ]


def _synthetic_dataset(n=120, seed=0):
    """Create separable synthetic data with higher heart rates and more dopamine in positive samples."""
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


def _bin_funcs_from_quads(x_quads):
    """Collect numerical feature values and build the real bin functions for tests."""
    lab_values = {}
    for quads in x_quads:
        for time, feature, value, unit in quads:
            if unit is None:
                continue
            lab = feature + " " + unit
            try:
                lab_values.setdefault(lab, []).append(float(value))
            except (ValueError, TypeError):
                pass
    return get_lab_bin_funcs(lab_values)


class TestCountFeatureExtractor(unittest.TestCase):

    def test_bin_counts_with_real_bin_funcs(self):
        """Verify value-to-bin assignment against the actual EHRFM bin functions."""
        funcs = get_lab_bin_funcs(
            {"心率 次/分": [70, 75, 80, 85, 90, 95, 100, 105, 110, 115]})
        
        self.assertEqual(funcs["心率 次/分"](70), 0)
        self.assertEqual(funcs["心率 次/分"](72), 1)
        self.assertEqual(funcs["心率 次/分"](111), 9)

        ext = CountFeatureExtractor(funcs, min_support=1)
        quads = [[(0.0, "心率", 70.0, "次/分"),
                  (1.0, "心率", 72.0, "次/分"),
                  (2.0, "心率", 72.0, "次/分"),
                  (3.0, "心率", 111.0, "次/分")]]
        cols = ext.build_feature_space(quads)
        mat = ext.to_matrix(quads)
        self.assertEqual(mat.shape, (1, len(cols)))
        self.assertFalse(np.isnan(mat).any())
        base = cols.index("cnt__心率 次/分__bin0")
        row = mat[0]
        self.assertEqual(row[base + 0], 1.0)   # 70
        self.assertEqual(row[base + 1], 2.0)   
        self.assertEqual(row[base + 9], 1.0)   # 111
        self.assertEqual(row[base:base + N_BINS].sum(), 4.0)  

    def test_event_and_global_columns(self):
        funcs = _bin_funcs_from_quads([_make_quads()])
        ext = CountFeatureExtractor(funcs, min_support=1)
        cols = ext.build_feature_space([_make_quads()])
        mat = ext.to_matrix([_make_quads()])
        row = mat[0]
        self.assertEqual(row[cols.index("event__药物=多巴胺")], 2.0)
        self.assertEqual(row[cols.index("event__手术=阑尾切除")], 1.0)
        self.assertEqual(row[cols.index("药物__count")], 2.0)
        self.assertEqual(row[cols.index("手术__count")], 1.0)
        self.assertEqual(row[cols.index("global__seq_len")], 7.0)
        self.assertEqual(row[cols.index("global__n_event")], 3.0)
        
        self.assertEqual(row[cols.index("global__n_numeric")], 3.0)
        self.assertEqual(row[cols.index("global__n_distinct_numeric")], 2.0)

    def test_min_support_and_missing_bin_func(self):
        x, _ = _synthetic_dataset(n=60, seed=1)
        x.append([(0.0, "药物", "稀有药", None),
                  (0.0, "性别", "男", None)])     
        funcs = _bin_funcs_from_quads(x)          
        self.assertNotIn("性别", funcs)
        ext = CountFeatureExtractor(funcs, min_support=10)
        cols = ext.build_feature_space(x)
        self.assertNotIn("event__药物=稀有药", cols)      
        self.assertFalse(any(c.startswith("cnt__性别") for c in cols))  

    def test_to_matrix_before_build_raises(self):
        ext = CountFeatureExtractor({}, min_support=1)
        with self.assertRaises(RuntimeError):
            ext.to_matrix([[]])

    def test_deterministic(self):
        x, _ = _synthetic_dataset(n=40, seed=3)
        funcs = _bin_funcs_from_quads(x)
        e1 = CountFeatureExtractor(funcs, min_support=2)
        e2 = CountFeatureExtractor(funcs, min_support=2)
        e1.build_feature_space(x)
        e2.build_feature_space(x)
        self.assertEqual(e1.feature_names, e2.feature_names)
        np.testing.assert_array_equal(e1.to_matrix(x), e2.to_matrix(x))


class TestCountModeEndToEnd(unittest.TestCase):
    """Exercise the two tabular models with CountFeatureExtractor on small synthetic inputs."""

    def _fit_predict(self, model_cls, **kw):
        x, y = _synthetic_dataset(n=160, seed=2)
        funcs = _bin_funcs_from_quads(x[:100])
        ext = CountFeatureExtractor(funcs, min_support=2)
        m = model_cls(seed=3407, min_support=2, extractor=ext, **kw)
        m.fit(x[:100], y[:100], x[100:130], y[100:130])
        p = m.predict_proba(x[130:])
        self.assertEqual(p.shape, (30,))
        self.assertTrue(np.all(p >= 0) and np.all(p <= 1))
        self.assertTrue(np.all(np.isfinite(p)))
        pos = [i - 130 for i in range(130, 160) if y[i] == 1]
        neg = [i - 130 for i in range(130, 160) if y[i] == 0]
        self.assertGreater(p[pos].mean(), p[neg].mean())   
        return m

    def test_logreg_count_mode(self):
        self._fit_predict(LogRegBaseline)

    def test_mlp_count_mode(self):
        from models.mlp_baseline import DEFAULT_MLP_PARAMS
        params = dict(DEFAULT_MLP_PARAMS)
        params["hidden_layer_sizes"] = (32,)
        self._fit_predict(MLPBaseline, params=params, max_epochs=30,
                          early_stopping_patience=5)


if __name__ == "__main__":
    unittest.main()
