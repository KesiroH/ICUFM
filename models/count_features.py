"""Count-based features aligned with EHRFM event inputs.

Numerical feature/unit keys expand into ten bin-count columns using training-only
decile boundaries supplied by the neural pipeline. Categorical atomic names and
coarse categories become event counts. Optional global columns are sequence
length, numerical/event counts, and distinct numerical features. Preserve original
Chinese category keys and tokens (docs/CHINESE_SCHEMA.md).

Use a bag of events, not time order or Qwen embeddings. max_tokens truncation
matches the neural input limit. Invalid/missing numerical values do not count.
Build columns from the selected training budget with min_support; absent values
are zero, not NaN."""
from collections import Counter

import numpy as np

from models.tabular_features import (
    CATEGORICAL_FEATURES,
    _is_categorical_event,
    _numeric_key,
)


N_BINS = 10


GLOBAL_COLUMNS = ("global__seq_len", "global__n_numeric",
                  "global__n_event", "global__n_distinct_numeric")


class CountFeatureExtractor:
    """Extract numerical-bin, categorical-event, and optional global counts.

lab_bin_funcs are fitted on the full eligible training split, without labels.
Features without a numerical bin function do not contribute numerical columns.
min_support counts stays in the selected training subset. max_tokens limits
events per stay; include_global controls the four global columns."""

    def __init__(self, lab_bin_funcs, min_support=10, max_tokens=None,
                 include_global=True):
        self.lab_bin_funcs = lab_bin_funcs
        self.min_support = min_support
        self.max_tokens = max_tokens
        self.include_global = include_global
        self.feature_names = None
        self._col_index = None      
        self._lab_bin_base = None   

    
    def build_feature_space(self, x_quads):
        """Build feature columns from the selected training subset using stay-level support.

Only numerical features with supplied bin functions create ten bin columns."""
        numeric_keys = Counter()
        event_names = Counter()
        for quads in x_quads:
            seen_num = set()
            seen_evt = set()
            for time, feature, value, unit in quads:
                if _is_categorical_event(feature, unit):
                    name = f"{feature}={value}"
                    if name not in seen_evt:
                        seen_evt.add(name)
                        event_names[name] += 1
                else:
                    key = _numeric_key(feature, unit)
                    if key not in seen_num:
                        seen_num.add(key)
                        numeric_keys[key] += 1
        cols = []
        lab_bin_base = {}
        for key in sorted(numeric_keys):
            if numeric_keys[key] >= self.min_support and key in self.lab_bin_funcs:
                lab_bin_base[key] = len(cols)
                cols.extend(f"cnt__{key}__bin{b}" for b in range(N_BINS))
        for name in sorted(event_names):
            if event_names[name] >= self.min_support:
                cols.append(f"event__{name}")
        for coarse in sorted(CATEGORICAL_FEATURES):
            cols.append(f"{coarse}__count")
        if self.include_global:
            cols.extend(GLOBAL_COLUMNS)
        self.feature_names = cols
        self._lab_bin_base = lab_bin_base
        self._col_index = {c: j for j, c in enumerate(cols)}
        return cols

    
    def to_matrix(self, x_quads):
        """Encode quads as a float32 count matrix without NaNs.

When max_tokens is set, truncate both feature counts and global summaries."""
        if self.feature_names is None:
            raise RuntimeError("build_feature_space() has not been called")
        n_cols = len(self.feature_names)
        mat = np.zeros((len(x_quads), n_cols), dtype=np.float32)
        col = self._col_index
        for i, quads in enumerate(x_quads):
            if self.max_tokens is not None:
                quads = quads[:self.max_tokens]
            n_numeric = 0
            n_event = 0
            numeric_keys = set()
            for time, feature, value, unit in quads:
                if _is_categorical_event(feature, unit):
                    n_event += 1
                    j = col.get(f"event__{feature}={value}")
                    if j is not None:
                        mat[i, j] += 1.0
                    j = col.get(f"{feature}__count")
                    if j is not None:
                        mat[i, j] += 1.0
                else:
                    key = _numeric_key(feature, unit)
                    fn = self.lab_bin_funcs.get(key)
                    if fn is None:
                        continue
                    try:
                        v = float(value)
                    except (ValueError, TypeError):
                        continue
                    b = fn(v)
                    if b is None:
                        continue
                    n_numeric += 1
                    numeric_keys.add(key)
                    base = self._lab_bin_base.get(key)
                    if base is not None:
                        mat[i, base + int(b)] += 1.0
            if self.include_global:
                mat[i, col["global__seq_len"]] = float(len(quads))
                mat[i, col["global__n_numeric"]] = float(n_numeric)
                mat[i, col["global__n_event"]] = float(n_event)
                mat[i, col["global__n_distinct_numeric"]] = float(len(numeric_keys))
        return mat
