"""Logistic regression on count features with training-only preprocessing."""
import json
import os
import pickle

import numpy as np

from models.tabular_features import (
    MedianScalerPreprocessor,
)

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
DEFAULT_LOGREG_PARAMS = {
    
    "solver": "lbfgs",
    
    
    
    "C": 1.0,
    
    
    "max_iter": 2000,
    
    
    "class_weight": None,
    
    "n_jobs": None,
}


class LogRegBaseline:
    """Fixed-window binary logistic-regression baseline with the shared tabular interface."""

    def __init__(self, params=None, seed=3407, min_support=10, extractor=None):
        self.params = dict(DEFAULT_LOGREG_PARAMS if params is None else params)
        self.seed = seed
        self.min_support = min_support
        
        if extractor is None:
            raise ValueError("Current experiments require a CountFeatureExtractor with training-fitted bins")
        self.extractor = extractor
        self.preprocessor = MedianScalerPreprocessor()
        self.clf = None
        self.constant_ = None          
        self.resolved_params_ = None

    
    @property
    def feature_names(self):
        return self.extractor.feature_names

    @feature_names.setter
    def feature_names(self, value):
        self.extractor.feature_names = value

    
    def fit(self, x_train_quads, y_train, x_val_quads=None, y_val=None):
        """Fit deterministic lbfgs regression; validation arguments are retained only for interface compatibility."""
        from sklearn.linear_model import LogisticRegression

        self.feature_names = self.extractor.build_feature_space(x_train_quads)
        x_tr = self.preprocessor.fit_transform(
            self.extractor.to_matrix(x_train_quads))
        y_tr = np.asarray(y_train, dtype=np.int32)

        params = dict(self.params)
        params["random_state"] = self.seed
        self.resolved_params_ = params

        if len(np.unique(y_tr)) < 2:
            
            self.constant_ = float(y_tr[0])
            return self
        self.clf = LogisticRegression(**params).fit(x_tr, y_tr)
        return self

    def predict_proba(self, x_quads):
        """Return positive-class probabilities as an array of shape [n_samples]."""
        if self.clf is None and self.constant_ is None:
            raise RuntimeError("fit() has not been called")
        if self.constant_ is not None:
            return np.full(len(x_quads), self.constant_, dtype=np.float64)
        mat = self.preprocessor.transform(self.extractor.to_matrix(x_quads))
        classes = list(self.clf.classes_)
        return self.clf.predict_proba(mat)[:, classes.index(1)]

    
    def save(self, save_dir):
        """Save the pickled model/preprocessor, feature names, and resolved parameters."""
        os.makedirs(save_dir, exist_ok=True)
        with open(os.path.join(save_dir, "logreg_model.pkl"), "wb") as f:
            pickle.dump({"clf": self.clf, "preprocessor": self.preprocessor,
                         "constant_": self.constant_}, f)
        with open(os.path.join(save_dir, "feature_names.json"), "w") as f:
            json.dump(self.feature_names, f, ensure_ascii=False)
        with open(os.path.join(save_dir, "params.json"), "w") as f:
            json.dump({
                "params": self.resolved_params_,
                "min_support": self.min_support,
                "extractor": type(self.extractor).__name__,
                "n_features": len(self.feature_names),
                "seed": self.seed,
                "feature_mode": "count",
                "preprocessing": "train median impute + standardize "
                                 "(fit on train only)",
                "class_weight": "none (aligned with unweighted NN CE / "
                                "lightgbm_spw1)",
            }, f, ensure_ascii=False, indent=2)
