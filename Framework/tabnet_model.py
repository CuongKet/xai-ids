"""TabNet attack-type classifier (Stage 2) with a scikit-learn style interface.

PyTorch and pytorch-tabnet are imported only when a model is built or loaded, so importing this module
never loads PyTorch. LightGBM and PyTorch must not be trained in the same process on macOS: their
separate OpenMP runtimes can deadlock.
"""

import json
import os

import numpy as np
import pandas as pd

DEFAULT_PARAMS = {
    "n_d": 8,
    "n_a": 8,
    "n_steps": 3,
    "gamma": 1.3,
    "lambda_sparse": 1e-3,
    "learning_rate": 2e-2,
    "batch_size": 1024,
    "virtual_batch_size": 128,
    "max_epochs": 100,
    "patience": 10,
}


def _as_float32(X):
    return np.ascontiguousarray(X.to_numpy() if isinstance(X, pd.DataFrame) else np.asarray(X), dtype=np.float32)


def _zip_base(path):
    path = os.fspath(path)
    return path[:-4] if path.endswith(".zip") else path


class TabNetModel:
    """Wraps pytorch_tabnet.TabNetClassifier.

    Labels must be 0..k-1 and every label must occur in the training data, so that column j of
    `predict_proba` is class j. Early stopping uses the validation log-loss only; the weights of the best
    epoch are restored after training.
    """

    def __init__(self, seed=42, device="cpu", verbose=0, **params):
        unknown = set(params) - set(DEFAULT_PARAMS)
        if unknown:
            raise ValueError(f"Unknown TabNet parameters: {sorted(unknown)}")
        self.params = dict(DEFAULT_PARAMS, **params)
        self.seed = seed
        self.device = device
        self.verbose = verbose
        self.model = None
        self.feature_names_ = None
        self.n_classes_ = None
        self.training_info_ = {}

    def _build(self):
        import torch
        from pytorch_tabnet.tab_model import TabNetClassifier

        p = self.params
        return TabNetClassifier(
            n_d=p["n_d"],
            n_a=p["n_a"],
            n_steps=p["n_steps"],
            gamma=p["gamma"],
            lambda_sparse=p["lambda_sparse"],
            optimizer_fn=torch.optim.Adam,
            optimizer_params={"lr": p["learning_rate"]},
            seed=self.seed,
            device_name=self.device,
            verbose=self.verbose,
        )

    def fit(self, X_train, y_train, X_val, y_val):
        y_train = np.asarray(y_train).astype(np.int64)
        y_val = np.asarray(y_val).astype(np.int64)
        n_classes = int(y_train.max()) + 1 if len(y_train) else 0
        missing = sorted(set(range(n_classes)) - set(np.unique(y_train).tolist()))
        if n_classes < 2 or missing or y_train.min() < 0:
            raise ValueError(f"Training labels must cover 0..k-1 with k >= 2 (missing: {missing})")
        if len(y_val) and (y_val.min() < 0 or y_val.max() >= n_classes):
            raise ValueError("Validation labels must be within the training label range")
        self.feature_names_ = list(X_train.columns) if isinstance(X_train, pd.DataFrame) else None
        self.n_classes_ = n_classes

        self.model = self._build()
        p = self.params
        self.model.fit(
            _as_float32(X_train),
            y_train,
            eval_set=[(_as_float32(X_val), y_val)],
            eval_name=["val"],
            eval_metric=["logloss"],
            max_epochs=p["max_epochs"],
            patience=p["patience"],
            batch_size=p["batch_size"],
            virtual_batch_size=p["virtual_batch_size"],
        )
        if list(self.model.classes_) != list(range(n_classes)):
            raise RuntimeError(f"Unexpected class order from TabNet: {list(self.model.classes_)}")
        history = self.model.history
        self.training_info_ = {
            "best_epoch": int(self.model.best_epoch),
            "best_val_logloss": float(self.model.best_cost),
            "epochs_run": len(history["loss"]),
        }
        return self

    def _check_X(self, X):
        if self.model is None:
            raise RuntimeError("Model is not fitted")
        if isinstance(X, pd.DataFrame) and self.feature_names_ is not None and list(X.columns) != self.feature_names_:
            raise ValueError("Feature columns differ from the training data")
        return _as_float32(X)

    def predict_proba(self, X):
        return self.model.predict_proba(self._check_X(X))

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)

    def explain_masks(self, X):
        """Per-row feature importances from TabNet's attention masks, normalised so each row sums to 1."""
        raw, _ = self.model.explain(self._check_X(X))
        raw = np.asarray(raw, dtype=np.float64)
        sums = raw.sum(axis=1, keepdims=True)
        return np.divide(raw, sums, out=np.zeros_like(raw), where=sums > 0)

    @property
    def feature_importances_(self):
        return self.model.feature_importances_

    def save(self, path):
        """Save to `<base>.zip` plus `<base>.json`; `path` may end in .zip or not. Returns the zip path."""
        base = _zip_base(path)
        zip_path = self.model.save_model(base)
        meta = {
            "params": self.params,
            "seed": self.seed,
            "feature_names": self.feature_names_,
            "n_classes": self.n_classes_,
            "training_info": self.training_info_,
        }
        with open(base + ".json", "w") as f:
            json.dump(meta, f, indent=2)
        return zip_path

    @classmethod
    def load(cls, path, device="cpu"):
        from pytorch_tabnet.tab_model import TabNetClassifier

        base = _zip_base(path)
        with open(base + ".json") as f:
            meta = json.load(f)
        obj = cls(seed=meta["seed"], device=device, **meta["params"])
        obj.model = TabNetClassifier(device_name=device)
        obj.model.load_model(base + ".zip")
        obj.feature_names_ = meta["feature_names"]
        obj.n_classes_ = meta["n_classes"]
        obj.training_info_ = meta["training_info"]
        return obj
