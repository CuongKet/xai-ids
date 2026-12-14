#!/usr/bin/env python
# coding: utf-8
"""
NSL-KDD Multi-Class Intrusion Detection & Explainable AI (SHAP/LIME) Runner

Fixes applied from audit:
- C1: Replaces blocking `input()` with `--model` CLI argument (falls back to interactive prompt only if omitted in a TTY).
- C2: Sets deterministic global seeds across Python, NumPy, and TensorFlow (incl. TF op determinism).
- C3: Sets AdaBoost `n_estimators=100` (was 1 decision stump).
- C4: Uses native multi-class classifiers (no `MultiOutputClassifier` wrapper that silently maps all-zero rows to Normal).
- C5/C6: Computes multi-class AUC-ROC from continuous probability scores (`y_proba`) and uses division-safe metrics (`eps`).
- C8/D7: Removes dead/commented code, wires `--explain` to `Shap_Lime.py` with single-pass SHAP caching.
- R1: LightGBM never silently falls back to another algorithm; fallback requires --allow-lgbm-fallback and is
      recorded under a different model name ("hgb_fallback").
- R2: Early stopping / model selection uses the held-out validation split from KDDTrain+ (X_val.pkl), never
      KDDTest+ and never oversampled duplicates (MLP, DNN and LightGBM).
- R3: "svm" is a real linear SVM (LinearSVC + sigmoid calibration for probabilities); the former
      SGD log-loss model is kept as "logreg" (it is logistic regression).
- R5: Dataset-agnostic: class names come from <data-dir>/meta.json, so the same runner trains and explains
      NSL-KDD, CICIDS-2017 and RoEduNet-SIMARGL2021 (see each suite's *_preprocessing.py).
- R4: Every run saves the trained model, validation + test metrics (JSON), test probabilities, and appends to
      outputs/results.csv; --seeds runs several seeds and writes a mean ± std summary.
"""

import argparse
import copy
import datetime as dt
import json
import os
import pickle
import random
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.preprocessing import LabelBinarizer

SEED = 42
# Used only when <data-dir>/meta.json is missing (original NSL-KDD layout).
NSL_KDD_CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
# Accepted names of the benign class in meta.json files written before `normal_class` was recorded.
KNOWN_NORMAL_NAMES = ("Normal", "BENIGN")

MODEL_REGISTRY = {
    "1": "ada",
    "ada": "ada",
    "2": "knn",
    "knn": "knn",
    "3": "mlp",
    "mlp": "mlp",
    "4": "rf",
    "rf": "rf",
    "5": "dnn",
    "dnn": "dnn",
    "6": "lgbm",
    "lgbm": "lgbm",
    "7": "svm",
    "svm": "svm",
    "8": "logreg",
    "logreg": "logreg",
}
# The seven classifiers of the benchmark; `logreg` is available separately.
PAPER_MODELS = ["ada", "knn", "mlp", "rf", "dnn", "lgbm", "svm"]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass
    except Exception:
        pass


def ACC(TP, TN, FP, FN):
    return (TP + TN) / max(TP + FP + FN + TN, 1e-7)


def PRECISION(TP, FP):
    return TP / (TP + FP + 1e-7)


def RECALL(TP, FN):
    return TP / (TP + FN + 1e-7)


def F1(Recall, Precision):
    return 2 * Recall * Precision / (Recall + Precision + 1e-7)


def BACC(TP, TN, FP, FN):
    return (TP / (TP + FN + 1e-7) + TN / (TN + FP + 1e-7)) * 0.5


def MCC(TP, TN, FP, FN):
    eps = 1e-7
    return (TN * TP - FN * FP) / (((TP + FP + eps) * (TP + FN + eps) * (TN + FP + eps) * (TN + FN + eps)) ** 0.5)


def load_dataset_meta(data_dir: str):
    """Return (class_names, normal_index) for a preprocessed dataset directory.

    `normal_index` comes from meta.json["normal_class"]. Older meta.json files without that key are accepted
    only if exactly one class has a known benign name (Normal, BENIGN); anything else stops the run.
    """
    meta_path = os.path.join(data_dir, "meta.json")
    if not os.path.exists(meta_path):
        print("No meta.json found; assuming NSL-KDD classes with 'Normal' as the normal class.")
        return list(NSL_KDD_CLASSES), NSL_KDD_CLASSES.index("Normal")
    with open(meta_path) as f:
        meta = json.load(f)
    class_names = list(meta["class_names"])
    print(f"Dataset: {meta.get('dataset', '?')} | feature set: {meta.get('feature_set', '-')} | classes: {class_names}")
    if "normal_class" in meta:
        if meta["normal_class"] not in class_names:
            raise SystemExit(f"{meta_path}: normal_class {meta['normal_class']!r} is not one of {class_names}")
        return class_names, class_names.index(meta["normal_class"])
    matches = [c for c in class_names if c in KNOWN_NORMAL_NAMES]
    if len(matches) != 1:
        raise SystemExit(
            f"{meta_path} has no 'normal_class' and the normal class cannot be identified from {class_names}. "
            "Re-run the dataset's preprocessing script."
        )
    print(f"meta.json has no 'normal_class'; using {matches[0]!r} (re-run preprocessing to record it).")
    return class_names, class_names.index(matches[0])


def _load_split_file(data_dir: str, filename: str):
    path = os.path.join(data_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing preprocessed file {path}. Run the dataset's preprocessing script first "
            "(Framework/NSL_preprossing.py, CICIDS-2017/cicids_preprocessing.py or "
            "RoEduNet-SIMARGL2021/simargl_preprocessing.py) "
            "(re-run it if X_val.pkl / Y_val.pkl are missing: they were added with the validation split)."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


def load_split_labels(data_dir: str, filename: str):
    y = np.asarray(_load_split_file(data_dir, filename))
    return np.argmax(y, axis=1) if y.ndim == 2 else y


def load_artifacts(data_dir: str):
    X_train, X_val, X_test = (_load_split_file(data_dir, f) for f in ("X_train.pkl", "X_val.pkl", "X_test.pkl"))
    y_train, y_val, y_test = (load_split_labels(data_dir, f) for f in ("Y_train.pkl", "Y_val.pkl", "Y_test.pkl"))

    # Guarantee identical feature order across splits
    feature_names = X_train.columns.tolist()
    X_val = X_val.reindex(columns=feature_names, fill_value=0.0)
    X_test = X_test.reindex(columns=feature_names, fill_value=0.0)
    return X_train, X_val, X_test, y_train, y_val, y_test


def load_train_val(data_dir: str):
    """Training and validation splits only; the test files are never opened (for tuning)."""
    X_train, X_val = (_load_split_file(data_dir, f) for f in ("X_train.pkl", "X_val.pkl"))
    y_train, y_val = (load_split_labels(data_dir, f) for f in ("Y_train.pkl", "Y_val.pkl"))
    X_val = X_val.reindex(columns=X_train.columns.tolist(), fill_value=0.0)
    return X_train, X_val, y_train, y_val


def to_binary_labels(y, normal_index: int):
    """Attack (1) for every class other than the normal class, normal (0) otherwise."""
    return (np.asarray(y) != normal_index).astype(np.int64)


BINARY_CLASS_NAMES = ["normal", "attack"]
THRESHOLD_METRICS = ["bin_fnr", "bin_fpr", "bin_precision", "bin_recall", "bin_f1", "macro_f1", "mcc"]


def threshold_metrics(y_bin, p_attack, threshold):
    """Binary metrics with "attack" predicted when P(attack) >= threshold, keys prefixed with `thr_`."""
    pred = (np.asarray(p_attack) >= threshold).astype(np.int64)
    proba = np.column_stack([1.0 - np.asarray(p_attack), np.asarray(p_attack)])
    m = evaluate_predictions(y_bin, pred, proba, BINARY_CLASS_NAMES, 0, split="threshold", verbose=False, report=False)
    return {f"thr_{k}": m[k] for k in THRESHOLD_METRICS}


def compute_top_k_anova_features(X_train: pd.DataFrame, y_train: np.ndarray, k: int = 15):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        selector = SelectKBest(score_func=f_classif, k="all")
        fit = selector.fit(X_train, y_train)
    scores = pd.Series(np.nan_to_num(fit.scores_, nan=0.0), index=X_train.columns)
    top_k = scores.nlargest(k).index.tolist()
    print(f"Top {k} ANOVA F-score features:", top_k)
    return top_k


def _train_mlp_with_val_early_stopping(X_train, y_train, X_val, y_val, n_classes, seed, max_epochs, patience):
    """sklearn's built-in early_stopping splits the (oversampled) training data; use the real val split instead."""
    from sklearn.neural_network import MLPClassifier

    classes = np.arange(n_classes)
    model = MLPClassifier(hidden_layer_sizes=(100, 50), random_state=seed, shuffle=True)
    best_loss, best_model, best_epoch, wait = np.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.partial_fit(X_train, y_train, classes=classes)
        val_loss = log_loss(y_val, model.predict_proba(X_val), labels=classes)
        if val_loss < best_loss - 1e-4:
            best_loss, best_model, best_epoch, wait = val_loss, copy.deepcopy(model), epoch, 0
        else:
            wait += 1
            if wait >= patience:
                break
    print(f"[MLP] Early stopping on validation log-loss: best epoch {best_epoch} (val_loss={best_loss:.4f})")
    return best_model, {"best_epoch": best_epoch, "best_val_loss": float(best_loss), "epochs_run": epoch}


def build_and_train_model(
    model_key: str,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_classes: int,
    seed: int = SEED,
    max_epochs: int = 200,
    patience: int = 10,
    allow_lgbm_fallback: bool = False,
):
    """Train one model on labels 0..n_classes-1. Returns (model, run_name, training_info, train_time)."""
    run_name = model_key
    info = {}
    start_train = time.time()

    if model_key == "ada":
        from sklearn.ensemble import AdaBoostClassifier
        from sklearn.tree import DecisionTreeClassifier

        model = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=3, class_weight="balanced", random_state=seed),
            n_estimators=100,
            learning_rate=0.5,
            random_state=seed,
        )
        model.fit(X_train, y_train)

    elif model_key == "knn":
        from sklearn.neighbors import KNeighborsClassifier

        model = KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1)
        model.fit(X_train, y_train)

    elif model_key == "mlp":
        model, info = _train_mlp_with_val_early_stopping(
            X_train, y_train, X_val, y_val, n_classes, seed, max_epochs=max_epochs, patience=patience
        )

    elif model_key == "rf":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=10,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

    elif model_key == "dnn":
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import Dense, Input
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.utils import to_categorical
        from sklearn.utils.class_weight import compute_class_weight

        y_train_cat = to_categorical(y_train, num_classes=n_classes)
        y_val_cat = to_categorical(y_val, num_classes=n_classes)
        weights = compute_class_weight("balanced", classes=np.arange(n_classes), y=y_train)
        class_weight_dict = {i: float(w) for i, w in enumerate(weights)}

        model = Sequential([
            Input(shape=(X_train.shape[1],)),
            Dense(128, activation="relu"),
            Dense(64, activation="relu"),
            Dense(n_classes, activation="softmax"),
        ])
        model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
        es = EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
        history = model.fit(
            X_train.to_numpy(dtype=np.float32),
            y_train_cat,
            validation_data=(X_val.to_numpy(dtype=np.float32), y_val_cat),
            epochs=max_epochs,
            batch_size=128,
            class_weight=class_weight_dict,
            callbacks=[es],
            shuffle=True,
            verbose=0,
        )
        val_losses = history.history["val_loss"]
        best_epoch = int(np.argmin(val_losses)) + 1
        info = {"best_epoch": best_epoch, "best_val_loss": float(min(val_losses)), "epochs_run": len(val_losses)}
        print(f"[DNN] Early stopping on validation loss: best epoch {best_epoch} (val_loss={min(val_losses):.4f})")

    elif model_key == "lgbm":
        try:
            import lightgbm
            from lightgbm import LGBMClassifier
        except OSError as exc:
            if not allow_lgbm_fallback:
                raise SystemExit(
                    f"LightGBM native library could not load ({exc}).\n"
                    "Install OpenMP (Apple Silicon: `arch -arm64 brew install libomp`; Intel: `brew install libomp`) "
                    "and re-run. Pass --allow-lgbm-fallback to use HistGradientBoostingClassifier instead "
                    "(results will be saved as 'hgb_fallback', NOT as LightGBM)."
                )
            print(f"[WARN] LightGBM unavailable ({exc}); using HistGradientBoostingClassifier as 'hgb_fallback'.")
            from sklearn.ensemble import HistGradientBoostingClassifier

            run_name = "hgb_fallback"
            model = HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=seed)
            model.fit(X_train, y_train)
        else:
            model = LGBMClassifier(
                n_estimators=1000,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
                verbose=-1,
            )
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                eval_metric="multi_logloss",
                callbacks=[lightgbm.early_stopping(stopping_rounds=50, verbose=False)],
            )
            info = {"best_iteration": int(model.best_iteration_)}
            print(f"[LGBM] Early stopping on validation log-loss: best iteration {model.best_iteration_}")

    elif model_key == "svm":
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.svm import LinearSVC

        # Linear SVM (hinge loss); sigmoid (Platt) calibration provides probabilities for AUC/SHAP/LIME.
        model = CalibratedClassifierCV(
            LinearSVC(C=1.0, class_weight="balanced", dual=False, max_iter=5000, random_state=seed),
            method="sigmoid",
            cv=3,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

    elif model_key == "logreg":
        from sklearn.linear_model import SGDClassifier

        # Logistic regression trained with SGD (log-loss). Formerly mislabelled as "svm".
        model = SGDClassifier(
            loss="log_loss",
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X_train, y_train)

    else:
        raise ValueError(f"Unsupported model key: {model_key}")

    train_time = time.time() - start_train
    print(f"[{run_name.upper()}] Time taken for training: {train_time:.2f} seconds")
    return model, run_name, info, train_time


def _ratio(num, den):
    return float(num) / float(den) if den > 0 else float("nan")


def confusion_rates(confusion, class_names, normal_index):
    """Miss-rate metrics from a confusion matrix (rows = true class, columns = predicted class).

    Per class: `<name>_support` (true rows) and `<name>_fnr` = FN / (TP + FN), NaN when the class has no rows.
    This is exact and therefore not identical to 1 - `<name>_recall`, which carries a small epsilon.

    If `normal_index` is given, a binary attack-vs-normal view is added: a row is an attack if its class is not
    the normal class. An attack predicted as a different attack type counts as detected here (it is still a miss
    in the per-class FNR). `bin_fnr` = attacks predicted normal / attacks; `bin_fpr` = normal rows predicted as
    any attack / normal rows. Pass `normal_index=None` when there is no normal class (attack-only data); no
    `bin_*` keys are produced then.
    """
    confusion = np.asarray(confusion)
    n_classes = len(class_names)
    if confusion.shape != (n_classes, n_classes):
        raise ValueError(f"confusion matrix shape {confusion.shape} does not match {n_classes} classes")
    rates = {}
    for i, name in enumerate(class_names):
        support = int(confusion[i, :].sum())
        rates[f"{name}_support"] = support
        rates[f"{name}_fnr"] = _ratio(support - confusion[i, i], support)
    if normal_index is None:
        return rates
    if not 0 <= normal_index < n_classes:
        raise ValueError(f"normal_index {normal_index} out of range for {n_classes} classes")
    attack = np.ones(n_classes, dtype=bool)
    attack[normal_index] = False
    tp = confusion[np.ix_(attack, attack)].sum()  # attack predicted as any attack
    fn = confusion[attack, normal_index].sum()  # attack predicted normal
    fp = confusion[normal_index, attack].sum()  # normal predicted as any attack
    tn = confusion[normal_index, normal_index]
    rates.update({
        "bin_fnr": _ratio(fn, tp + fn),
        "bin_fpr": _ratio(fp, fp + tn),
        "bin_precision": _ratio(tp, tp + fp),
        "bin_recall": _ratio(tp, tp + fn),
        "bin_f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "bin_support_attack": int(tp + fn),
        "bin_support_normal": int(fp + tn),
    })
    return rates


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    class_names,
    normal_index,
    split: str = "test",
    verbose: bool = True,
    report: bool = True,
):
    """Print the report and return a flat dict of metrics (`report=False` prints nothing).

    `class_names` defines the label ids 0..n-1. `normal_index` is the id of the normal class, or None for
    attack-only data (see `confusion_rates`).
    """
    class_names = list(class_names)
    labels = list(range(len(class_names)))
    confusion = confusion_matrix(y_true, y_pred, labels=labels)

    try:
        if len(labels) == 2:
            roc_auc = roc_auc_score(y_true, y_proba[:, 1])
        else:
            lb = LabelBinarizer()
            lb.fit(labels)
            roc_auc = roc_auc_score(lb.transform(y_true), y_proba, multi_class="ovr", average="macro")
    except ValueError:
        roc_auc = float("nan")

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "macro_auc": roc_auc,
    }

    per_class_lines = []
    for i, class_name in enumerate(class_names):
        TP = confusion[i, i]
        FP = confusion[:, i].sum() - TP
        FN = confusion[i, :].sum() - TP
        TN = confusion.sum() - TP - FP - FN
        Precision, Recall = PRECISION(TP, FP), RECALL(TP, FN)
        cls = {
            "acc": ACC(TP, TN, FP, FN),
            "precision": Precision,
            "recall": Recall,
            "f1": F1(Recall, Precision),
            "bacc": BACC(TP, TN, FP, FN),
            "mcc": MCC(TP, TN, FP, FN),
        }
        for k, v in cls.items():
            metrics[f"{class_name}_{k}"] = v
        per_class_lines.append(
            f"Metrics for {class_name:6s} -> "
            f"Acc: {cls['acc']:.4f} | Prec: {cls['precision']:.4f} | Rec: {cls['recall']:.4f} | "
            f"F1: {cls['f1']:.4f} | BACC: {cls['bacc']:.4f} | MCC: {cls['mcc']:.4f}"
        )
    metrics.update(confusion_rates(confusion, class_names, normal_index))
    metrics = {k: float(v) for k, v in metrics.items()}
    metrics["confusion_matrix"] = confusion.tolist()

    if verbose:
        print(f"\n[{split.upper()}] Classification Report:")
        print(classification_report(y_true, y_pred, labels=labels, target_names=class_names, zero_division=0))
        print("Confusion Matrix:")
        print(confusion)
    if report:
        print(
            f"\n[{split.upper()}] Macro F1: {metrics['macro_f1']:.4f} | Overall MCC: {metrics['mcc']:.4f} | "
            f"Macro AUC-ROC (prob): {metrics['macro_auc']:.4f}"
            + (f" | Attack FNR: {metrics['bin_fnr']:.4f} | False-alarm rate: {metrics['bin_fpr']:.4f}" if "bin_fnr" in metrics else "")
            + "\n"
        )
    if verbose:
        print("\n".join(per_class_lines))
        print("-" * 81)
    return metrics


def save_run(model, run_name, seed, run_dir, record, y_proba_test):
    os.makedirs(run_dir, exist_ok=True)
    if run_name == "dnn":
        model_path = os.path.join(run_dir, "model.keras")
        model.save(model_path)
    else:
        import joblib
        model_path = os.path.join(run_dir, "model.joblib")
        joblib.dump(model, model_path)
    np.save(os.path.join(run_dir, "test_proba.npy"), y_proba_test)
    record = dict(record, model_path=model_path)
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(record, f, indent=2)
    print(f"[SAVE] Model, metrics.json and test_proba.npy saved to {run_dir}")


def append_results_csv(path, rows):
    """Append rows; if the existing file has different columns, rewrite it with the union of columns."""
    df = pd.DataFrame(rows)
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        df.to_csv(path, index=False)
        return
    existing_columns = pd.read_csv(path, nrows=0).columns.tolist()
    if existing_columns == df.columns.tolist():
        df.to_csv(path, mode="a", header=False, index=False)
        return
    old = pd.read_csv(path)
    pd.concat([old, df], ignore_index=True, sort=False).to_csv(path, index=False)


def prompt_model_choice() -> str:
    print("Select the model to train and predict:")
    print("1. AdaBoost Classifier (ada)")
    print("2. K-Nearest Neighbors (knn)")
    print("3. Multi-Layer Perceptron (mlp)")
    print("4. Random Forest Classifier (rf)")
    print("5. Deep Neural Network (dnn)")
    print("6. LightGBM (lgbm)")
    print("7. Linear SVM, calibrated (svm)")
    print("8. Logistic Regression via SGD (logreg)")
    choice = input("Enter your choice (1-8 or name): ").strip().lower()
    if choice not in MODEL_REGISTRY:
        raise ValueError(f"Invalid model choice: {choice!r}")
    return MODEL_REGISTRY[choice]


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if base_dir not in sys.path:
        sys.path.insert(0, base_dir)

    from Shap_Lime import (
        compute_shap_explanations,
        get_probability_fn,
        lime_plot,
        shap_barplots,
        shap_beeswarmplot,
        shap_waterfallplot,
    )

    parser = argparse.ArgumentParser(description="Train & explain NSL-KDD intrusion detection models.")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model choice: 1-8 or one of {ada, knn, mlp, rf, dnn, lgbm, svm, logreg, all}. "
        "'all' runs the 7 benchmark models (excludes logreg).",
    )
    parser.add_argument("--data-dir", type=str, default=base_dir, help="Directory with preprocessed .pkl files.")
    parser.add_argument("--output-dir", type=str, default=None, help="Default: <data-dir>/outputs")
    parser.add_argument("--explain", action="store_true", help="Run SHAP and LIME explanations (first seed only).")
    parser.add_argument("--shap-samples", type=int, default=100, help="Number of stratified test samples for SHAP.")
    parser.add_argument("--row-index", type=int, default=0, help="Test row for local Waterfall/LIME plots (same row for both).")
    parser.add_argument("--class-index", type=int, default=1, help="Target class index for beeswarm/waterfall (see meta.json class_names).")
    parser.add_argument("--seed", type=int, default=SEED, help="Single seed (ignored if --seeds is given).")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Run each model for several seeds, e.g. --seeds 42 43 44 45 46.")
    parser.add_argument("--max-epochs", type=int, default=200, help="Max epochs for MLP/DNN (early stopping on validation).")
    parser.add_argument("--patience", type=int, default=10, help="Early-stopping patience (epochs) for MLP/DNN.")
    parser.add_argument("--allow-lgbm-fallback", action="store_true", help="If LightGBM cannot load, use HistGradientBoosting (saved as 'hgb_fallback').")
    parser.add_argument("--quiet", action="store_true", help="Only print headline metrics.")
    parser.add_argument(
        "--binary", action="store_true",
        help="Attack-vs-normal mode (Stage 1 comparison): labels are derived from meta.json['normal_class'] and an "
        "alert threshold is chosen on validation under --max-fpr.",
    )
    parser.add_argument("--max-fpr", type=float, default=0.01, help="With --binary: false-alarm budget on validation.")
    args = parser.parse_args()

    seeds = args.seeds or [args.seed]
    if args.output_dir is None:
        args.output_dir = os.path.join(args.data_dir, "outputs")

    class_names, normal_index = load_dataset_meta(args.data_dir)
    original_normal_index = normal_index
    if args.binary:
        # Imported here: two_stage imports this module at load time.
        from two_stage import select_threshold

        class_names, normal_index = list(BINARY_CLASS_NAMES), 0
    if not 0 <= args.class_index < len(class_names):
        raise SystemExit(f"--class-index must be in [0, {len(class_names) - 1}] for this dataset")

    if args.model is None:
        model_keys = [prompt_model_choice()] if sys.stdin.isatty() else ["rf"]
    elif args.model.lower() == "all":
        model_keys = list(PAPER_MODELS)
    else:
        key = args.model.lower()
        if key not in MODEL_REGISTRY:
            raise SystemExit(f"Invalid --model {args.model!r}. Choose from {sorted(set(MODEL_REGISTRY.values()))} or 'all'.")
        model_keys = [MODEL_REGISTRY[key]]

    set_seed(seeds[0])
    X_train, X_val, X_test, y_train, y_val, y_test = load_artifacts(args.data_dir)
    if args.binary:
        y_train, y_val, y_test = (to_binary_labels(y, original_normal_index) for y in (y_train, y_val, y_test))
        print(f"Binary labels: attack rows train={int(y_train.sum())}, val={int(y_val.sum())}, test={int(y_test.sum())}")
    print(f"Loaded splits: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")
    if not 0 <= args.row_index < len(X_test):
        raise SystemExit(f"--row-index must be in [0, {len(X_test) - 1}]")
    row_label = X_test.index[args.row_index]
    compute_top_k_anova_features(X_train, y_train, k=15)

    os.makedirs(args.output_dir, exist_ok=True)
    invocation_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    results_csv = os.path.join(args.output_dir, "results.csv")
    invocation_rows = []

    for mkey in model_keys:
        for seed_i, seed in enumerate(seeds):
            print(f"\n==================== Running Model: {mkey.upper()} | seed={seed} ====================")
            set_seed(seed)
            model, run_name, train_info, train_time = build_and_train_model(
                mkey,
                X_train,
                y_train,
                X_val,
                y_val,
                n_classes=len(class_names),
                seed=seed,
                max_epochs=args.max_epochs,
                patience=args.patience,
                allow_lgbm_fallback=args.allow_lgbm_fallback,
            )

            proba_fn = get_probability_fn(model)
            y_proba_val = proba_fn(X_val)
            start_pred = time.time()
            y_proba_test = proba_fn(X_test)
            pred_time = time.time() - start_pred
            print(f"[{run_name.upper()}] Time taken for test prediction: {pred_time:.2f} seconds")

            val_metrics = evaluate_predictions(
                y_val, np.argmax(y_proba_val, axis=1), y_proba_val, class_names, normal_index, split="val", verbose=False
            )
            test_metrics = evaluate_predictions(
                y_test, np.argmax(y_proba_test, axis=1), y_proba_test, class_names, normal_index,
                split="test", verbose=not args.quiet,
            )

            extra_rows = {"val": {}, "test": {}}
            binary_record = {}
            if args.binary:
                thr = select_threshold(y_val, y_proba_val[:, 1], args.max_fpr)
                pred_ms_per_1k = 1000.0 * 1000.0 * pred_time / max(len(X_test), 1)
                for split, y_s, p_s in (("val", y_val, y_proba_val), ("test", y_test, y_proba_test)):
                    extra_rows[split] = {
                        "threshold": thr["threshold"],
                        "threshold_rule": thr["rule"],
                        "max_fpr": args.max_fpr,
                        "pred_ms_per_1k": pred_ms_per_1k,
                        **threshold_metrics(y_s, p_s[:, 1], thr["threshold"]),
                    }
                print(
                    f"[{run_name.upper()}] threshold {thr['threshold']:.6g} ({thr['rule']}) | "
                    f"val FNR {extra_rows['val']['thr_bin_fnr']:.4f} FPR {extra_rows['val']['thr_bin_fpr']:.4f} | "
                    f"test FNR {extra_rows['test']['thr_bin_fnr']:.4f} FPR {extra_rows['test']['thr_bin_fpr']:.4f}"
                )
                binary_record = {
                    "binary": True,
                    "threshold": thr,
                    "pred_ms_per_1k": pred_ms_per_1k,
                    "val_at_threshold": extra_rows["val"],
                    "test_at_threshold": extra_rows["test"],
                }

            run_dir = os.path.join(args.output_dir, "runs", run_name, f"seed{seed}")
            record = {
                "invocation_id": invocation_id,
                "model": run_name,
                "estimator": model.__class__.__name__,
                "seed": seed,
                "train_time_s": train_time,
                "test_pred_time_s": pred_time,
                "training_info": train_info,
                "n_train": int(len(X_train)),
                "n_val": int(len(X_val)),
                "n_test": int(len(X_test)),
                "val": val_metrics,
                "test": test_metrics,
                **binary_record,
            }
            save_run(model, run_name, seed, run_dir, record, y_proba_test)

            for split, m in (("val", val_metrics), ("test", test_metrics)):
                row = {
                    "invocation_id": invocation_id,
                    "model": run_name,
                    "seed": seed,
                    "split": split,
                    "train_time_s": round(train_time, 3),
                }
                row.update({k: v for k, v in m.items() if k != "confusion_matrix"})
                row.update(extra_rows[split])
                invocation_rows.append(row)
            append_results_csv(results_csv, invocation_rows[-2:])

            if args.explain and seed_i == 0:
                explain_dir = os.path.join(args.output_dir, "explanations", run_name, f"seed{seed}")
                os.makedirs(explain_dir, exist_ok=True)
                precomputed = compute_shap_explanations(
                    model,
                    X_train,
                    X_test,
                    y_test=y_test,
                    max_samples=args.shap_samples,
                    seed=seed,
                    cache_path=os.path.join(args.output_dir, "shap_cache", f"shap_{run_name}"),
                    include_index=row_label,
                )
                shap_barplots(
                    model, X_train, X_test,
                    class_names=class_names,
                    output_path=os.path.join(explain_dir, "shap_bar.png"),
                    precomputed=precomputed,
                )
                shap_beeswarmplot(
                    model, X_train, X_test,
                    class_index=args.class_index,
                    class_names=class_names,
                    output_path=os.path.join(explain_dir, f"shap_beeswarm_cls{args.class_index}.png"),
                    precomputed=precomputed,
                )
                shap_waterfallplot(
                    model, X_train, X_test,
                    instance_index=row_label,
                    class_index=args.class_index,
                    class_names=class_names,
                    output_path=os.path.join(explain_dir, f"shap_waterfall_row{args.row_index}.png"),
                    precomputed=precomputed,
                )
                lime_plot(
                    model, X_train, X_test,
                    Y_train=y_train,
                    row_index=row_label,
                    class_names=class_names,
                    seed=seed,
                    output_html=os.path.join(explain_dir, f"lime_row{args.row_index}.html"),
                    output_png=os.path.join(explain_dir, f"lime_row{args.row_index}.png"),
                )

    # Mean ± std summary over seeds for this invocation
    df = pd.DataFrame(invocation_rows)
    headline = ["accuracy", "macro_f1", "weighted_f1", "mcc", "macro_auc"] + [f"{c}_recall" for c in class_names]
    headline += [c for c in ["bin_fnr", "bin_fpr"] if c in df.columns] + [f"{c}_fnr" for c in class_names]
    headline += [c for c in ["thr_bin_fnr", "thr_bin_fpr", "thr_bin_f1", "pred_ms_per_1k"] if c in df.columns]
    summary = df.groupby(["model", "split"])[headline].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "n_seeds", df.groupby(["model", "split"]).size())
    summary_path = os.path.join(args.output_dir, f"summary_{invocation_id}.csv")
    summary.to_csv(summary_path)
    print("\n==================== Summary (mean ± std over seeds) ====================")
    for (model_name, split), r in summary.iterrows():
        parts = " | ".join(
            f"{m}: {r[f'{m}_mean']:.4f}" + (f" ± {r[f'{m}_std']:.4f}" if r["n_seeds"] > 1 else "")
            for m in ("macro_f1", "mcc", "macro_auc", "bin_fnr", "bin_fpr", "thr_bin_fnr", "thr_bin_fpr")
            if f"{m}_mean" in r
        )
        print(f"{model_name:13s} [{split:4s}] n={int(r['n_seeds'])} | {parts}")
    print(f"\nSaved summary to {summary_path}; all runs appended to {results_csv}")


if __name__ == "__main__":
    main()
