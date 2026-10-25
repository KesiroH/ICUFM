"""MLP on count features with training-only preprocessing."""
import copy
import json
import os
import pickle

import numpy as np

from models.tabular_features import (
    MedianScalerPreprocessor,
)

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
DEFAULT_MLP_PARAMS = {
    
    
    "hidden_layer_sizes": (256,),
    
    "activation": "relu",
    
    "solver": "adam",
    
    "learning_rate_init": 1e-3,
    
    "alpha": 1e-4,
    
    "batch_size": 256,
}


MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10


class MLPBaseline:
    """Fixed-window binary MLP baseline with the shared tabular interface."""

    def __init__(self, params=None, seed=3407, max_epochs=MAX_EPOCHS,
                 early_stopping_patience=EARLY_STOPPING_PATIENCE, min_support=10,
                 extractor=None):
        self.params = dict(DEFAULT_MLP_PARAMS if params is None else params)
        self.seed = seed
        self.max_epochs = max_epochs
        self.early_stopping_patience = early_stopping_patience
        self.min_support = min_support
        
        if extractor is None:
            raise ValueError("Current experiments require a CountFeatureExtractor with training-fitted bins")
        self.extractor = extractor
        self.preprocessor = MedianScalerPreprocessor()
        self.clf = None
        self.constant_ = None          
        self.best_epoch_ = None        
        self.val_auprc_curve_ = []     
        self.resolved_params_ = None

    
    @property
    def feature_names(self):
        return self.extractor.feature_names

    @feature_names.setter
    def feature_names(self, value):
        self.extractor.feature_names = value

    
    def fit(self, x_train_quads, y_train, x_val_quads=None, y_val=None):
        """Train the MLP; when validation is supplied, early-stop on its AUPRC and restore the best epoch.

Otherwise train for max_epochs."""
        from sklearn.metrics import average_precision_score
        from sklearn.neural_network import MLPClassifier

        self.feature_names = self.extractor.build_feature_space(x_train_quads)
        x_tr = self.preprocessor.fit_transform(
            self.extractor.to_matrix(x_train_quads))
        y_tr = np.asarray(y_train, dtype=np.int32)

        params = dict(self.params)
        params["random_state"] = self.seed
        params["batch_size"] = min(params["batch_size"], len(y_tr))
        self.resolved_params_ = params

        if len(np.unique(y_tr)) < 2:
            
            self.constant_ = float(y_tr[0])
            return self

        use_val = x_val_quads is not None and y_val is not None
        if use_val:
            x_va = self.preprocessor.transform(
                self.extractor.to_matrix(x_val_quads))
            y_va = np.asarray(y_val, dtype=np.int32)

        ctor_params = {k: v for k, v in params.items()}
        clf = MLPClassifier(**ctor_params)
        classes = np.array([0, 1], dtype=np.int32)

        best_auprc, best_state, bad = -1.0, None, 0
        for epoch in range(self.max_epochs):
            clf.partial_fit(x_tr, y_tr, classes=classes)
            if not use_val:
                continue
            va = clf.predict_proba(x_va)[:, 1]
            auprc = float(average_precision_score(y_va, va))
            self.val_auprc_curve_.append(auprc)
            if auprc > best_auprc:
                best_auprc, best_state, bad = auprc, copy.deepcopy(clf), 0
                self.best_epoch_ = epoch
            else:
                bad += 1
                if bad >= self.early_stopping_patience:
                    break

        self.clf = best_state if best_state is not None else clf
        return self

    def predict_proba(self, x_quads):
        """Return positive-class probabilities from the best-epoch weights."""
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
        with open(os.path.join(save_dir, "mlp_model.pkl"), "wb") as f:
            pickle.dump({"clf": self.clf, "preprocessor": self.preprocessor,
                         "constant_": self.constant_}, f)
        with open(os.path.join(save_dir, "feature_names.json"), "w") as f:
            json.dump(self.feature_names, f, ensure_ascii=False)
        with open(os.path.join(save_dir, "params.json"), "w") as f:
            json.dump({
                "params": self.resolved_params_,
                "max_epochs": self.max_epochs,
                "early_stopping_patience": self.early_stopping_patience,
                "best_epoch": self.best_epoch_,
                "val_auprc_curve": self.val_auprc_curve_,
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
