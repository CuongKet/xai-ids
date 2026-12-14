"""
Shared leak-free split / scale / save helpers for tabular NIDS datasets.

Used by CICIDS-2017/cicids_preprocessing.py and RoEduNet-SIMARGL2021/simargl_preprocessing.py.
Produces the same artifacts as Framework/NSL_preprossing.py (X/Y_{train,val,test}.pkl plus
one-hot Y_*_bin.pkl) and a meta.json with the class names, so Framework/All_models.py can
train and explain any of the datasets with `--data-dir <dir>`.

Order of operations (each step only ever fits on the training split):
  1. stratified train / val / test split (seeded)
  2. one-hot encoder (handle_unknown='ignore') and scaler fit on train, applied to val and test
  3. optional oversampling of the TRAINING split only
The fitted scaler and encoder are saved as preprocessor.joblib (see preprocessor.py).
"""

import json
import os
import pickle
from collections import Counter
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer, MaxAbsScaler, MinMaxScaler, OneHotEncoder, StandardScaler

from preprocessor import FittedPreprocessor, check_reproduces

SCALERS = {"maxabs": MaxAbsScaler, "minmax": MinMaxScaler, "standard": StandardScaler}


def stratified_cap(X: pd.DataFrame, y: np.ndarray, max_rows: Optional[int], seed: int, min_per_class: int = 20):
    """
    Stratified subsample to about `max_rows` rows. Each class keeps its share of `max_rows`, but never fewer than
    `min_per_class` rows (or all its rows if it has fewer), so rare classes survive the later stratified
    train / val / test split.
    """
    if not max_rows or len(X) <= max_rows:
        return X, y
    y = np.asarray(y)
    rng = np.random.RandomState(seed)
    frac = max_rows / len(X)
    keep = []
    for cls in np.unique(y):
        idx = np.flatnonzero(y == cls)
        n = min(len(idx), max(min_per_class, int(round(len(idx) * frac))))
        keep.append(rng.choice(idx, size=n, replace=False))
    keep = np.sort(np.concatenate(keep))
    print(f"Stratified subsample: {len(X):,} -> {len(keep):,} rows (>= {min_per_class} per class)")
    return X.iloc[keep].reset_index(drop=True), y[keep]


def split_scale_save(
    X: pd.DataFrame,
    y: np.ndarray,
    class_names: List[str],
    output_dir: str,
    categorical_cols: Optional[List[str]] = None,
    test_size: float = 0.3,
    val_size: float = 0.1,
    scaler: str = "maxabs",
    oversample: str = "none",
    seed: int = 42,
    meta_extra: Optional[dict] = None,
    *,
    normal_class: str,
):
    """
    Args:
        X: raw features (numeric + categorical columns); y: integer labels 0..n_classes-1.
        normal_class: name of the benign class in `class_names`; stored as meta.json["normal_class"].
        test_size: fraction of all rows held out as the test set.
        val_size: fraction of all rows held out as the validation set (taken from the non-test part).
        oversample: 'none' or 'balance' (RandomOverSampler on the training split only).
    """
    if normal_class not in class_names:
        raise ValueError(f"normal_class {normal_class!r} is not one of {list(class_names)}")
    categorical_cols = list(categorical_cols or [])
    numeric_cols = [c for c in X.columns if c not in categorical_cols]
    y = np.asarray(y, dtype=np.int64)

    # 1. Stratified, seeded train / val / test split
    X_tmp, X_test_raw, y_tmp, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_size / (1.0 - test_size), stratify=y_tmp, random_state=seed
    )

    # 2. Fit transforms on train only
    sc = SCALERS[scaler]()
    parts = {}
    num_train = sc.fit_transform(X_train_raw[numeric_cols].to_numpy(dtype=np.float64))
    parts["train"] = [num_train]
    parts["val"] = [sc.transform(X_val_raw[numeric_cols].to_numpy(dtype=np.float64))]
    parts["test"] = [sc.transform(X_test_raw[numeric_cols].to_numpy(dtype=np.float64))]
    feature_names = list(numeric_cols)
    ohe = None

    if categorical_cols:
        try:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse=False, dtype=np.float64)
        parts["train"].append(ohe.fit_transform(X_train_raw[categorical_cols].astype(str)))
        parts["val"].append(ohe.transform(X_val_raw[categorical_cols].astype(str)))
        parts["test"].append(ohe.transform(X_test_raw[categorical_cols].astype(str)))
        for col, cats in zip(categorical_cols, ohe.categories_):
            feature_names.extend(f"{col}_{c}" for c in cats)

    X_train, X_val, X_test = (
        pd.DataFrame(np.hstack(parts[s]).astype(np.float32), columns=feature_names) for s in ("train", "val", "test")
    )
    pre = FittedPreprocessor(list(X.columns), numeric_cols, categorical_cols, sc, ohe, feature_names, np.float32,
                             dataset=(meta_extra or {}).get("dataset"))
    check_reproduces(pre, {"val": X_val_raw, "test": X_test_raw}, {"val": X_val, "test": X_test})

    def dist(v):
        return {class_names[k]: n for k, n in sorted(Counter(v.tolist()).items())}

    print(f"Train {X_train.shape}: {dist(y_train)}")
    print(f"Val   {X_val.shape}: {dist(y_val)}")
    print(f"Test  {X_test.shape}: {dist(y_test)}")

    # 3. Optional oversampling, training split only
    if oversample == "balance":
        from imblearn.over_sampling import RandomOverSampler

        ros = RandomOverSampler(sampling_strategy="not majority", random_state=seed)
        X_train, y_train = ros.fit_resample(X_train, y_train)
        print(f"Train after balancing oversampling {X_train.shape}: {dist(y_train)}")
    elif oversample != "none":
        raise ValueError(f"Unknown oversample mode {oversample!r}")

    lb = LabelBinarizer().fit(np.arange(len(class_names)))
    os.makedirs(output_dir, exist_ok=True)
    artifacts = {
        "X_train.pkl": X_train,
        "X_val.pkl": X_val,
        "X_test.pkl": X_test,
        "Y_train.pkl": np.asarray(y_train, dtype=np.int64),
        "Y_val.pkl": y_val,
        "Y_test.pkl": y_test,
        "Y_train_bin.pkl": lb.transform(y_train),
        "Y_val_bin.pkl": lb.transform(y_val),
        "Y_test_bin.pkl": lb.transform(y_test),
    }
    for fname, obj in artifacts.items():
        with open(os.path.join(output_dir, fname), "wb") as fp:
            pickle.dump(obj, fp, protocol=pickle.HIGHEST_PROTOCOL)
    pre.save(output_dir)

    meta = {
        "class_names": list(class_names),
        "normal_class": normal_class,
        "feature_names": feature_names,
        "categorical_columns": categorical_cols,
        "scaler": scaler,
        "oversample": oversample,
        "test_size": test_size,
        "val_size": val_size,
        "seed": seed,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "preprocessor": pre.meta(),
    }
    meta.update(meta_extra or {})
    with open(os.path.join(output_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved preprocessed datasets and meta.json to {output_dir}")
    return meta


RESAMPLE_METHODS = ("none", "smote", "kmeans_smote")


def resample_attacks(X, y, method: str, seed: int, *, kmeans_clusters: int = 100, k_neighbors: int = 2):
    """Oversample every class below the largest one up to the largest class size.

    Intended for the Stage 2 training split only (attack rows); never call it on validation or test data.
    Each minority class is resampled separately from the original rows, so synthetic rows are never built
    from other synthetic rows and a class that cannot be handled by k-Means SMOTE does not affect the others.

    Per class with n rows:
      - n < 2: random oversampling (duplicates of the single row);
      - method "smote": SMOTE with k_neighbors = min(5, n - 1);
      - method "kmeans_smote": k-Means SMOTE (MiniBatchKMeans with `kmeans_clusters` clusters); if it fails
        for this class, the SMOTE rule above is used and the reason is logged.

    Returns (X_out, y_out, is_synthetic, log):
      - X_out / y_out: the original rows unchanged and first, then the synthetic rows class by class
        (a DataFrame keeps its columns; synthetic rows get index labels after the largest original label);
      - is_synthetic: boolean mask, True for the appended rows;
      - log: one dict per class with n_before, n_after, method_used and fallback_reason (plus trimmed_surplus
        when k-Means SMOTE created more rows than needed; the extra rows at the end are dropped).
    """
    if method not in RESAMPLE_METHODS:
        raise ValueError(f"Unknown resampling method {method!r}; choose from {RESAMPLE_METHODS}")
    is_frame = isinstance(X, pd.DataFrame)
    X_arr = X.to_numpy() if is_frame else np.asarray(X)
    y_arr = np.asarray(y)
    if len(X_arr) != len(y_arr):
        raise ValueError("X and y have different numbers of rows")
    classes, counts = np.unique(y_arr, return_counts=True)
    n_max = int(counts.max())

    log = []
    new_X, new_y = [], []
    for cls, n in zip(classes.tolist(), counts.tolist()):
        entry = {"class": cls, "n_before": int(n), "n_after": int(n), "method_used": "none", "fallback_reason": None}
        log.append(entry)
        if method == "none" or n >= n_max:
            continue
        target = {cls: n_max}
        if n < 2:
            from imblearn.over_sampling import RandomOverSampler

            sampler, used = RandomOverSampler(sampling_strategy=target, random_state=seed), "random"
            entry["fallback_reason"] = "fewer than 2 rows"
        elif method == "kmeans_smote":
            sampler, used = _kmeans_smote(target, seed, kmeans_clusters, k_neighbors), "kmeans_smote"
        else:
            sampler, used = _smote(target, seed, n), "smote"

        try:
            X_new, y_new = _synthetic_part(sampler, X_arr, y_arr)
        except (RuntimeError, ValueError) as exc:
            if used != "kmeans_smote":
                raise
            entry["fallback_reason"] = f"{type(exc).__name__}: {exc}"
            sampler, used = _smote(target, seed, n), "smote"
            X_new, y_new = _synthetic_part(sampler, X_arr, y_arr)
        surplus = len(y_new) - (n_max - n)
        if surplus > 0:  # k-Means SMOTE rounds per cluster and can create a few rows too many
            X_new, y_new = X_new[: n_max - n], y_new[: n_max - n]
            entry["trimmed_surplus"] = int(surplus)
        entry["method_used"] = used
        entry["n_after"] = int(n + len(y_new))
        new_X.append(X_new)
        new_y.append(y_new)

    n_new = sum(len(part) for part in new_y)
    is_synthetic = np.r_[np.zeros(len(y_arr), dtype=bool), np.ones(n_new, dtype=bool)]
    if n_new == 0:
        X_out = X.copy() if is_frame else X_arr.copy()
        return X_out, y_arr.copy(), is_synthetic, log

    X_syn = np.vstack(new_X).astype(X_arr.dtype, copy=False)
    y_out = np.r_[y_arr, np.concatenate(new_y)].astype(y_arr.dtype, copy=False)
    if is_frame:
        start = int(X.index.max()) + 1 if len(X) and pd.api.types.is_integer_dtype(X.index) else len(X)
        X_syn = pd.DataFrame(X_syn, columns=X.columns, index=pd.RangeIndex(start, start + n_new))
        X_out = pd.concat([X, X_syn])
    else:
        X_out = np.vstack([X_arr, X_syn])
    return X_out, y_out, is_synthetic, log


def resample_with_normal(X, y, normal_index, method: str, seed: int, *, kmeans_clusters: int = 100):
    """Resampling for a model trained on all classes (single-stage comparison model).

    The synthetic rows are made from the attack rows only, exactly as for Stage 2 (`resample_attacks` on the
    attack rows: every attack class is raised to the size of the largest attack class), and appended to the
    full training split. The normal rows are never resampled and do not take part in the clustering, so the
    synthetic attack rows are the same as those Stage 2 trains on.

    Returns (X_out, y_out, is_synthetic, log) as `resample_attacks`, with every original row first.
    """
    y_arr = np.asarray(y)
    attack = y_arr != normal_index
    is_frame = isinstance(X, pd.DataFrame)
    X_att = X[attack] if is_frame else np.asarray(X)[attack]
    X_res, y_res, syn, log = resample_attacks(X_att, y_arr[attack], method, seed, kmeans_clusters=kmeans_clusters)
    n_normal = int((~attack).sum())
    log = [{"class": normal_index, "n_before": n_normal, "n_after": n_normal, "method_used": "none",
            "fallback_reason": None}] + log
    log.sort(key=lambda e: e["class"])
    is_synthetic = np.r_[np.zeros(len(y_arr), dtype=bool), np.ones(int(syn.sum()), dtype=bool)]
    y_out = np.r_[y_arr, y_res[syn]].astype(y_arr.dtype, copy=False)
    if is_frame:
        X_syn = X_res[syn]
        start = int(X.index.max()) + 1 if len(X) and pd.api.types.is_integer_dtype(X.index) else len(X)
        X_syn = X_syn.set_axis(pd.RangeIndex(start, start + len(X_syn)), axis=0)
        X_out = pd.concat([X, X_syn])
    else:
        X_out = np.vstack([np.asarray(X), X_res[syn]])
    return X_out, y_out, is_synthetic, log


def _smote(target, seed, n):
    from imblearn.over_sampling import SMOTE

    return SMOTE(sampling_strategy=target, k_neighbors=min(5, n - 1), random_state=seed)


def _kmeans_smote(target, seed, n_clusters, k_neighbors):
    from imblearn.over_sampling import KMeansSMOTE
    from sklearn.cluster import MiniBatchKMeans

    return KMeansSMOTE(
        sampling_strategy=target,
        kmeans_estimator=MiniBatchKMeans(n_clusters=n_clusters, n_init=3, random_state=seed),
        k_neighbors=k_neighbors,
        cluster_balance_threshold="auto",
        random_state=seed,
    )


def _synthetic_part(sampler, X_arr, y_arr):
    """Run one sampler and return only the rows it appended; the original rows must come back unchanged."""
    X_res, y_res = sampler.fit_resample(X_arr, y_arr)
    n = len(y_arr)
    if not (np.array_equal(X_res[:n], X_arr) and np.array_equal(y_res[:n], y_arr)):
        raise AssertionError(f"{type(sampler).__name__} did not keep the original rows first and unchanged")
    return X_res[n:], y_res[n:]
