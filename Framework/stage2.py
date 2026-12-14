#!/usr/bin/env python
"""Stage 2 attack-type classifier, trained and evaluated on attack rows only (oracle Stage 1).

Normal rows are removed from train, val and test using meta.json["normal_class"]; the remaining attack
classes are mapped to ids 0..k-1. Only the training split is resampled. Features and scaling are the
preprocessed files as saved: nothing is refitted here.

--all-classes trains the same model on all classes including normal (single-stage comparison model); with
resampling, attack classes are raised to the size of the largest attack class (the same target as Stage 2)
and the normal class is left unchanged.
--params reads tuned TabNet settings (and optionally `kmeans_clusters`) from a JSON file.
--save-all-proba also saves the class probabilities for every val and test row, which the two-stage
runner (two_stage.py) combines with Stage 1.

One model per process: LightGBM and PyTorch (TabNet) must not be trained in the same process on macOS,
because their separate OpenMP runtimes can deadlock.

Example:
    .venv/bin/python Framework/stage2.py --data-dir Framework/data/nsl_none \
        --model tabnet --resample kmeans_smote --seeds 42 43 44 45 46
"""

import argparse
import datetime as dt
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from All_models import (  # noqa: E402
    append_results_csv,
    build_and_train_model,
    evaluate_predictions,
    load_artifacts,
    load_dataset_meta,
)
from prep_utils import RESAMPLE_METHODS, resample_attacks  # noqa: E402

STAGE2_MODELS = ("tabnet", "lgbm")
DEFAULT_KMEANS_CLUSTERS = 100
# Epoch budget and patience come from the command line, so they are not part of a parameter file.
RUN_CONTROL_PARAMS = ("max_epochs", "patience")


def load_params(path):
    """Read a parameter file: TabNet settings plus an optional `kmeans_clusters`.

    Returns (tabnet_params, kmeans_clusters or None). Unknown keys stop the run.
    """
    from tabnet_model import DEFAULT_PARAMS

    if path is None:
        return {}, None
    with open(path) as f:
        params = json.load(f)
    kmeans_clusters = params.pop("kmeans_clusters", None)
    allowed = set(DEFAULT_PARAMS) - set(RUN_CONTROL_PARAMS)
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise SystemExit(f"{path}: unknown parameters {unknown}; allowed: {sorted(allowed)} and kmeans_clusters")
    return params, (int(kmeans_clusters) if kmeans_clusters is not None else None)


def resample_target(train_counts, normal_index, all_classes):
    """Target class size for resampling: the largest attack class (None = largest class, Stage 2 default)."""
    if not all_classes:
        return None
    attack_counts = [int(c) for i, c in enumerate(train_counts) if i != normal_index]
    return max(attack_counts)


def label_map(class_names, normal_index):
    """Return (original_ids, attack_names) for the attack classes; new id j is original id original_ids[j]."""
    if not 0 <= normal_index < len(class_names):
        raise ValueError(f"normal_index {normal_index} out of range for {len(class_names)} classes")
    original_ids = [i for i in range(len(class_names)) if i != normal_index]
    return original_ids, [class_names[i] for i in original_ids]


def stage2_labels(class_names, normal_index, all_classes):
    """Return (original_ids, names, eval_normal_index) for Stage 2 (attack classes) or single-stage (all classes)."""
    if all_classes:
        return list(range(len(class_names))), list(class_names), normal_index
    original_ids, names = label_map(class_names, normal_index)
    return original_ids, names, None


def attack_subset(X, y, normal_index, original_ids):
    """Keep only attack rows and relabel them to 0..k-1 (order of `original_ids`)."""
    y = np.asarray(y)
    mask = y != normal_index
    lookup = {orig: new for new, orig in enumerate(original_ids)}
    unknown = sorted(set(np.unique(y[mask]).tolist()) - set(lookup))
    if unknown:
        raise ValueError(f"Labels {unknown} are not in the label map")
    y_new = np.array([lookup[v] for v in y[mask].tolist()], dtype=np.int64)
    return X[mask], y_new


def train_stage2(model_key, X_train, y_train, X_val, y_val, n_classes, seed, args):
    """Returns (model, predict_proba function, training_info, train_time)."""
    if model_key == "tabnet":
        from tabnet_model import TabNetModel

        start = time.time()
        model = TabNetModel(
            seed=seed,
            device=args.device,
            verbose=0 if args.quiet else 1,
            max_epochs=args.max_epochs,
            patience=args.patience,
            **args.tabnet_params,
        ).fit(X_train, y_train, X_val, y_val)
        train_time = time.time() - start
        print(f"[TABNET] best epoch {model.training_info_['best_epoch']} | {train_time:.1f}s")
        return model, model.predict_proba, model.training_info_, train_time

    if "torch" in sys.modules:
        raise SystemExit("PyTorch is loaded in this process; train LightGBM in a separate process (OpenMP deadlock).")
    model, run_name, info, train_time = build_and_train_model(
        "lgbm", X_train, y_train, X_val, y_val, n_classes=n_classes, seed=seed
    )
    if run_name != "lgbm":
        raise SystemExit(f"Expected LightGBM, got {run_name}")
    return model, model.predict_proba, info, train_time


def save_model(model, model_key, run_dir):
    if model_key == "tabnet":
        return model.save(os.path.join(run_dir, "model.zip"))
    import joblib

    path = os.path.join(run_dir, "model.joblib")
    joblib.dump(model, path)
    return path


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the Stage 2 attack-type classifier on attack rows only.")
    parser.add_argument("--data-dir", required=True, help="Preprocessed dataset directory (X/Y_*.pkl + meta.json).")
    parser.add_argument("--model", required=True, choices=STAGE2_MODELS)
    parser.add_argument("--resample", default="none", choices=RESAMPLE_METHODS, help="Training split only.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--output-dir", default=None, help="Default: <data-dir>/outputs/stage2")
    parser.add_argument("--max-epochs", type=int, default=100, help="TabNet only.")
    parser.add_argument("--patience", type=int, default=10, help="TabNet early-stopping patience (epochs).")
    parser.add_argument("--device", default="cpu", help="TabNet device (cpu gives reproducible runs).")
    parser.add_argument("--quiet", action="store_true", help="Only print headline metrics.")
    parser.add_argument(
        "--all-classes", action="store_true",
        help="Single-stage mode: train and evaluate on all classes including normal (comparison model).",
    )
    parser.add_argument(
        "--save-all-proba", action="store_true",
        help="Also save class probabilities for every val and test row (original order) for the two-stage runner.",
    )
    parser.add_argument(
        "--params", default=None,
        help="JSON file with tuned TabNet settings and optionally kmeans_clusters (written by p4_tune.py).",
    )
    parser.add_argument(
        "--kmeans-clusters", type=int, default=None,
        help=f"k-Means SMOTE cluster count (default {DEFAULT_KMEANS_CLUSTERS}; a value in --params takes precedence).",
    )
    args = parser.parse_args()
    args.tabnet_params, params_clusters = load_params(args.params)
    if args.tabnet_params and args.model != "tabnet":
        raise SystemExit("--params with TabNet settings requires --model tabnet")
    if params_clusters is not None:
        if args.kmeans_clusters is not None and args.kmeans_clusters != params_clusters:
            print(f"[PARAMS] kmeans_clusters={params_clusters} from {args.params} overrides --kmeans-clusters")
        args.kmeans_clusters = params_clusters
    elif args.kmeans_clusters is None:
        args.kmeans_clusters = DEFAULT_KMEANS_CLUSTERS

    output_dir = args.output_dir or os.path.join(args.data_dir, "outputs", "stage2")
    os.makedirs(output_dir, exist_ok=True)
    run_name = f"{args.model}_{args.resample}" + ("_all" if args.all_classes else "")

    class_names, normal_index = load_dataset_meta(args.data_dir)
    original_ids, attack_names, eval_normal_index = stage2_labels(class_names, normal_index, args.all_classes)
    X_train, X_val_all, X_test_all, y_train, y_val, y_test = load_artifacts(args.data_dir)
    if args.all_classes:
        X_val, X_test = X_val_all, X_test_all
    else:
        X_train, y_train = attack_subset(X_train, y_train, normal_index, original_ids)
        X_val, y_val = attack_subset(X_val_all, y_val, normal_index, original_ids)
        X_test, y_test = attack_subset(X_test_all, y_test, normal_index, original_ids)
    n_classes = len(attack_names)
    train_counts = np.bincount(y_train, minlength=n_classes)
    if (train_counts == 0).any():
        empty = [attack_names[i] for i in np.flatnonzero(train_counts == 0)]
        raise SystemExit(f"Classes without training rows: {empty}")
    if args.all_classes and args.resample != "none" and train_counts[normal_index] != train_counts.max():
        raise SystemExit("Single-stage resampling expects the normal class to be the largest (it must not be oversampled).")
    target_count = resample_target(train_counts, normal_index, args.all_classes)
    print(f"{'Single-stage' if args.all_classes else 'Stage 2'} classes: {attack_names}")
    print(f"Rows: train={len(y_train)} {train_counts.tolist()}, val={len(y_val)}, test={len(y_test)}")

    label_info = {
        "names": attack_names,
        "original_ids": original_ids,
        "normal_class": class_names[normal_index],
        "all_classes": bool(args.all_classes),
    }
    invocation_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    results_csv = os.path.join(output_dir, "results.csv")
    rows = []

    for seed in args.seeds:
        print(f"\n==================== Stage 2: {run_name.upper()} | seed={seed} ====================")
        random.seed(seed)
        np.random.seed(seed)
        X_res, y_res, is_synthetic, resampling_log = resample_attacks(
            X_train, y_train, args.resample, seed, kmeans_clusters=args.kmeans_clusters, target_count=target_count
        )
        for entry in resampling_log:
            entry["class_name"] = attack_names[entry["class"]]
            print(
                f"[RESAMPLE] {entry['class_name']}: {entry['n_before']} -> {entry['n_after']} ({entry['method_used']})"
                + (f" fallback: {entry['fallback_reason']}" if entry["fallback_reason"] else "")
            )

        model, proba_fn, train_info, train_time = train_stage2(
            args.model, X_res, y_res, X_val, y_val, n_classes, seed, args
        )
        y_proba_val = proba_fn(X_val)
        start_pred = time.time()
        y_proba_test = proba_fn(X_test)
        pred_time = time.time() - start_pred

        val_metrics = evaluate_predictions(
            y_val, np.argmax(y_proba_val, axis=1), y_proba_val, attack_names, eval_normal_index,
            split="val", verbose=False,
        )
        test_metrics = evaluate_predictions(
            y_test, np.argmax(y_proba_test, axis=1), y_proba_test, attack_names, eval_normal_index, split="test",
            verbose=not args.quiet,
        )

        run_dir = os.path.join(output_dir, "runs", run_name, f"seed{seed}")
        os.makedirs(run_dir, exist_ok=True)
        model_path = save_model(model, args.model, run_dir)
        np.save(os.path.join(run_dir, "test_proba.npy"), y_proba_test)
        if args.save_all_proba:
            np.save(os.path.join(run_dir, "proba_val_all.npy"), proba_fn(X_val_all))
            np.save(os.path.join(run_dir, "proba_test_all.npy"), proba_fn(X_test_all))
        with open(os.path.join(run_dir, "label_map.json"), "w") as f:
            json.dump(label_info, f, indent=2)
        with open(os.path.join(run_dir, "resampling_log.json"), "w") as f:
            json.dump(
                {
                    "method": args.resample,
                    "seed": seed,
                    "kmeans_clusters": args.kmeans_clusters,
                    "target_count": target_count,
                    "classes": resampling_log,
                },
                f,
                indent=2,
            )
        record = {
            "invocation_id": invocation_id,
            "model": run_name,
            "estimator": args.model,
            "all_classes": bool(args.all_classes),
            "resample": args.resample,
            "seed": seed,
            "train_time_s": train_time,
            "test_pred_time_s": pred_time,
            "training_info": train_info,
            "params_file": args.params,
            "tabnet_params": args.tabnet_params,
            "kmeans_clusters": args.kmeans_clusters,
            "n_train_original": int(len(y_train)),
            "n_train_synthetic": int(is_synthetic.sum()),
            "n_val": int(len(y_val)),
            "n_test": int(len(y_test)),
            "model_path": model_path,
            "val": val_metrics,
            "test": test_metrics,
        }
        with open(os.path.join(run_dir, "metrics.json"), "w") as f:
            json.dump(record, f, indent=2)
        print(f"[SAVE] {run_dir}")

        for split, m in (("val", val_metrics), ("test", test_metrics)):
            row = {
                "invocation_id": invocation_id,
                "model": run_name,
                "resample": args.resample,
                "seed": seed,
                "split": split,
                "train_time_s": round(train_time, 3),
            }
            row.update({k: v for k, v in m.items() if k != "confusion_matrix"})
            rows.append(row)
        append_results_csv(results_csv, rows[-2:])

    df = pd.DataFrame(rows)
    headline = ["accuracy", "macro_f1", "weighted_f1", "mcc", "macro_auc"]
    headline += [f"{c}_recall" for c in attack_names] + [f"{c}_fnr" for c in attack_names]
    summary = df.groupby(["model", "split"])[headline].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "n_seeds", df.groupby(["model", "split"]).size())
    summary_path = os.path.join(output_dir, f"summary_{invocation_id}.csv")
    summary.to_csv(summary_path)
    print("\n==================== Summary (mean ± std over seeds) ====================")
    for (name, split), r in summary.iterrows():
        parts = " | ".join(
            f"{m}: {r[f'{m}_mean']:.4f}" + (f" ± {r[f'{m}_std']:.4f}" if r["n_seeds"] > 1 else "")
            for m in ("macro_f1", "mcc", "macro_auc")
        )
        print(f"{name:20s} [{split:4s}] n={int(r['n_seeds'])} | {parts}")
    print(f"\nSaved summary to {summary_path}; all runs appended to {results_csv}")


if __name__ == "__main__":
    main()
