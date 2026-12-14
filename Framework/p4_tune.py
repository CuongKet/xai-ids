#!/usr/bin/env python
"""Stage 2 hyperparameter search on the validation split (attack rows only).

Only the training and validation files are read; the test split is never opened. Every configuration is
trained in its own process (TabNet only), so one failure does not stop the search and memory is released.

Stage A: for each resampling option, 8 TabNet configurations (the defaults first, then 7 distinct
configurations drawn once from a fixed grid with a fixed random generator), k-Means SMOTE with 100 clusters.
Stage B: for k-Means SMOTE only, its best stage-A configuration with other cluster counts.
Score: attack-only validation macro-F1; ties go to the configuration evaluated first.

Outputs in --output-dir: runs/<resample>/<name>.json (one per configuration), tuning.csv, and
best_<resample>.json, the parameter file for stage2.py / two_stage.py (--params).

Example:
    .venv/bin/python Framework/p4_tune.py --data-dir Framework/data/nsl_none
"""

import argparse
import itertools
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from All_models import evaluate_predictions, load_dataset_meta, load_train_val  # noqa: E402
from prep_utils import RESAMPLE_METHODS, resample_attacks  # noqa: E402

GRID = {
    "n_d": [8, 16, 32],  # n_a = n_d
    "n_steps": [3, 4, 5],
    "gamma": [1.0, 1.3, 1.5],
    "lambda_sparse": [1e-4, 1e-3, 1e-2],
    "batch": [(1024, 128), (2048, 256)],  # (batch_size, virtual_batch_size)
}
DEFAULT_CONFIG = {"n_d": 8, "n_steps": 3, "gamma": 1.3, "lambda_sparse": 1e-3, "batch": (1024, 128)}
N_CONFIGS = 8
GRID_SEED = 0
STAGE_A_CLUSTERS = 100
STAGE_B_CLUSTERS = (50, 200)


def _tabnet_params(c):
    batch_size, virtual_batch_size = c["batch"]
    return {
        "n_d": c["n_d"],
        "n_a": c["n_d"],
        "n_steps": c["n_steps"],
        "gamma": c["gamma"],
        "lambda_sparse": c["lambda_sparse"],
        "batch_size": batch_size,
        "virtual_batch_size": virtual_batch_size,
    }


def grid_configs(n=N_CONFIGS, seed=GRID_SEED):
    """The defaults first, then n-1 distinct non-default grid points drawn without replacement."""
    keys = list(GRID)
    points = [dict(zip(keys, values)) for values in itertools.product(*(GRID[k] for k in keys))]
    if DEFAULT_CONFIG not in points:
        raise AssertionError("The default configuration must be a grid point")
    others = [p for p in points if p != DEFAULT_CONFIG]
    picks = np.random.default_rng(seed).choice(len(others), size=n - 1, replace=False)
    return [_tabnet_params(DEFAULT_CONFIG)] + [_tabnet_params(others[i]) for i in sorted(picks.tolist())]


def load_tuning_data(data_dir):
    """Attack-only training and validation rows with Stage 2 labels; the test files are not read."""
    from stage2 import attack_subset, stage2_labels

    class_names, normal_index = load_dataset_meta(data_dir)
    original_ids, attack_names, _ = stage2_labels(class_names, normal_index, all_classes=False)
    X_train, X_val, y_train, y_val = load_train_val(data_dir)
    X_train, y_train = attack_subset(X_train, y_train, normal_index, original_ids)
    X_val, y_val = attack_subset(X_val, y_val, normal_index, original_ids)
    return X_train, y_train, X_val, y_val, attack_names


def pick_best(results):
    """Index of the highest validation macro-F1; the first one wins ties."""
    scores = np.array([r["val_macro_f1"] for r in results], dtype=float)
    return int(np.nanargmax(scores))


# ---------------------------------------------------------------- one configuration (child process)


def cmd_one(args):
    from tabnet_model import TabNetModel

    params = json.loads(args.params_json)
    X_train, y_train, X_val, y_val, attack_names = load_tuning_data(args.data_dir)
    np.random.seed(args.seed)
    X_res, y_res, _, log = resample_attacks(
        X_train, y_train, args.resample, args.seed, kmeans_clusters=args.kmeans_clusters
    )
    start = time.time()
    model = TabNetModel(
        seed=args.seed, device=args.device, verbose=0, max_epochs=args.max_epochs, patience=args.patience, **params
    ).fit(X_res, y_res, X_val, y_val)
    train_time = time.time() - start
    proba = model.predict_proba(X_val)
    m = evaluate_predictions(y_val, np.argmax(proba, axis=1), proba, attack_names, None, split="val", verbose=False)
    result = {
        "resample": args.resample,
        "kmeans_clusters": args.kmeans_clusters,
        "params": params,
        "seed": args.seed,
        "val_macro_f1": m["macro_f1"],
        "val_mcc": m["mcc"],
        **{f"val_{c}_recall": m[f"{c}_recall"] for c in attack_names},
        **{f"val_{c}_support": m[f"{c}_support"] for c in attack_names},
        "best_epoch": model.training_info_["best_epoch"],
        "train_time_s": train_time,
        "n_train_resampled": int(len(y_res)),
        "resampling_methods": {str(e["class"]): e["method_used"] for e in log},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, args.out)
    print(f"[TUNE] {args.resample} k={args.kmeans_clusters} {params} -> val macro-F1 {m['macro_f1']:.4f} ({train_time:.0f}s)")


# ---------------------------------------------------------------- search (parent process)


def run_config(args, resample, name, params, clusters):
    out = os.path.join(args.output_dir, "runs", resample, f"{name}.json")
    if args.force or not os.path.exists(out):
        cmd = [
            sys.executable, os.path.abspath(__file__), "one", "--data-dir", args.data_dir, "--resample", resample,
            "--params-json", json.dumps(params), "--kmeans-clusters", str(clusters), "--seed", str(args.seed),
            "--max-epochs", str(args.max_epochs), "--patience", str(args.patience), "--device", args.device,
            "--out", out,
        ]
        log_path = os.path.join(args.output_dir, "runs", resample, f"{name}.log")
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "w") as log:
            code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        if code != 0:
            print(f"[TUNE] {resample}/{name} failed (exit {code}); see {log_path}")
            return None
    with open(out) as f:
        result = json.load(f)
    result["name"] = name
    print(f"[TUNE] {resample}/{name}: val macro-F1 {result['val_macro_f1']:.4f}")
    return result


def cmd_search(args):
    args.output_dir = args.output_dir or os.path.join(args.data_dir, "outputs", "p4", "e2_tune")
    os.makedirs(args.output_dir, exist_ok=True)
    configs = grid_configs()
    resamples = args.resamples
    if args.smoke:
        configs, resamples, args.max_epochs = configs[:2], ["none"], min(args.max_epochs, 3)

    rows = []
    for resample in resamples:
        results = []
        for i, params in enumerate(configs):
            r = run_config(args, resample, f"cfg{i}", params, STAGE_A_CLUSTERS)
            if r is not None:
                results.append(r)
        if not results:
            raise SystemExit(f"Every configuration failed for {resample}")
        best = results[pick_best(results)]
        if resample == "kmeans_smote" and not args.smoke:
            for k in STAGE_B_CLUSTERS:
                r = run_config(args, resample, f"{best['name']}_k{k}", best["params"], k)
                if r is not None:
                    results.append(r)
            best = results[pick_best(results)]
        for r in results:
            rows.append({
                "resample": resample,
                "name": r["name"],
                "chosen": r is best,
                "kmeans_clusters": r["kmeans_clusters"] if resample == "kmeans_smote" else None,
                **r["params"],
                **{k: v for k, v in r.items() if k.startswith("val_")},
                "best_epoch": r["best_epoch"],
                "train_time_s": r["train_time_s"],
            })
        chosen = dict(best["params"])
        if resample == "kmeans_smote":
            chosen["kmeans_clusters"] = best["kmeans_clusters"]
        with open(os.path.join(args.output_dir, f"best_{resample}.json"), "w") as f:
            json.dump(chosen, f, indent=2)
        print(f"[TUNE] best for {resample}: {best['name']} (val macro-F1 {best['val_macro_f1']:.4f})")

    pd.DataFrame(rows).to_csv(os.path.join(args.output_dir, "tuning.csv"), index=False)
    print(f"Saved {os.path.join(args.output_dir, 'tuning.csv')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command")

    po = sub.add_parser("one", help="Train and score one configuration (used by the search).")
    po.add_argument("--data-dir", required=True)
    po.add_argument("--resample", required=True, choices=RESAMPLE_METHODS)
    po.add_argument("--params-json", required=True)
    po.add_argument("--kmeans-clusters", type=int, default=STAGE_A_CLUSTERS)
    po.add_argument("--seed", type=int, default=42)
    po.add_argument("--max-epochs", type=int, default=100)
    po.add_argument("--patience", type=int, default=10)
    po.add_argument("--device", default="cpu")
    po.add_argument("--out", required=True)

    parser.add_argument("--data-dir")
    parser.add_argument("--output-dir", default=None, help="Default: <data-dir>/outputs/p4/e2_tune")
    parser.add_argument("--resamples", nargs="+", default=list(RESAMPLE_METHODS), choices=RESAMPLE_METHODS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true", help="2 configurations, 'none' only, at most 3 epochs.")
    parser.add_argument("--force", action="store_true", help="Re-run configurations that already have a result file.")

    args = parser.parse_args()
    if args.command == "one":
        cmd_one(args)
        return
    if not args.data_dir:
        parser.error("--data-dir is required")
    cmd_search(args)


if __name__ == "__main__":
    main()
