"""Shared categorical detection, feature keys, and training-only tabular preprocessing."""
import numpy as np

# Retain original category keys; English meanings are in docs/CHINESE_SCHEMA.md.
CATEGORICAL_FEATURES = frozenset(("手术", "诊断", "药物", "process", "diagnose", "drug", "Procedure", "Diagnosis", "Drug"))

def _is_categorical_event(feature, unit):
    """Recognize original coarse category keys with unit=None; match the downstream loader."""
    return feature in CATEGORICAL_FEATURES and unit is None


def _numeric_key(feature, unit):
    """Combine feature and unit with a space; omit an empty or missing unit."""
    return feature + " " + unit if unit is not None and unit != "" else feature


class MedianScalerPreprocessor:
    """Impute medians and standardize using training-only statistics.

All-NaN training columns fall back to zero; zero standard deviations use one.
Validation and test data are transformed without refitting."""

    def __init__(self):
        self.medians_ = None
        self.means_ = None
        self.stds_ = None

    def fit(self, mat):
        n_cols = mat.shape[1]
        med = np.zeros(n_cols, dtype=np.float64)
        for j in range(n_cols):
            col = mat[:, j]
            col = col[~np.isnan(col)]
            med[j] = np.median(col) if col.size else 0.0
        self.medians_ = med
        filled = self._fill(mat)
        self.means_ = filled.mean(axis=0)
        stds = filled.std(axis=0)
        stds[stds == 0] = 1.0
        self.stds_ = stds
        return self

    def _fill(self, mat):
        return np.where(np.isnan(mat), self.medians_, mat)

    def transform(self, mat):
        if self.medians_ is None:
            raise RuntimeError("fit() has not been called")
        return ((self._fill(mat) - self.means_) / self.stds_).astype(np.float32)

    def fit_transform(self, mat):
        return self.fit(mat).transform(mat)

