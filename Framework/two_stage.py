#!/usr/bin/env python
"""Two-stage intrusion detection: Stage 1 LightGBM (normal vs attack) -> Stage 2 TabNet (attack type).

Each stage runs in its own process and the stages exchange files: LightGBM and PyTorch must not be
trained in the same process on macOS, because their separate OpenMP runtimes can deadlock.

Subcommands:
  stage1   train LightGBM on binary labels, choose the alert threshold on validation, save P(attack)
  combine  join the saved Stage 1 and Stage 2 outputs (no training) and evaluate them
  run      for each seed: stage1, Framework/stage2.py (TabNet, attack rows only), combine, each as a
           separate process; then a mean ± std summary

Validation is used only for early stopping and the threshold; the test split only for evaluation.

Example:
    .venv/bin/python Framework/two_stage.py run --data-dir Framework/data/nsl_none \
        --resample kmeans_smote --seeds 42 43 44 45 46
"""

import argparse
import datetime as dt
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from All_models import append_results_csv, evaluate_predictions, load_artifacts, load_dataset_meta  # noqa: E402
from prep_utils import RESAMPLE_METHODS  # noqa: E402

STAGE1_CLASS_NAMES = ["normal", "attack"]


# ---------------------------------------------------------------- pure helpers


def binary_rates(y_bin, p_attack, threshold):
    """(FNR, FPR) when rows with p_attack >= threshold are flagged as attacks."""
    y_bin = np.asarray(y_bin).astype(bool)
    flagged = np.asarray(p_attack) >= threshold
    n_attack, n_normal = y_bin.sum(), (~y_bin).sum()
    fnr = float((~flagged & y_bin).sum() / n_attack) if n_attack else float("nan")
    fpr = float((flagged & ~y_bin).sum() / n_normal) if n_normal else float("nan")
    return fnr, fpr


def select_threshold(y_bin, p_attack, max_fpr):
    """Choose the alert threshold on validation data.

    Rule: the smallest finite threshold whose false-alarm rate is <= max_fpr (the most sensitive threshold
    inside the false-alarm budget). If none qualifies: the finite threshold with the lowest false-alarm rate
    (smallest such threshold), rule "fallback_min_fpr". Rows with p_attack >= threshold are flagged.
    """
    from sklearn.metrics import roc_curve

    y_bin = np.asarray(y_bin).astype(int)
    if len(np.unique(y_bin)) != 2:
        raise ValueError("Threshold selection needs both normal and attack rows")
    fpr, tpr, thresholds = roc_curve(y_bin, p_attack, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    fpr, tpr, thresholds = fpr[finite], tpr[finite], thresholds[finite]
    within = np.flatnonzero(fpr <= max_fpr)
    if len(within):
        candidates, rule = within, "min_threshold_within_max_fpr"
    else:
        candidates, rule = np.flatnonzero(fpr == fpr.min()), "fallback_min_fpr"
    i = candidates[np.argmin(thresholds[candidates])]
    return {
        "threshold": float(thresholds[i]),
        "rule": rule,
        "max_fpr": float(max_fpr),
        "val_fpr": float(fpr[i]),
        "val_fnr": float(1.0 - tpr[i]),
    }


def compose(p_attack, q, original_ids, n_classes, normal_index, threshold):
    """Combine Stage 1 and Stage 2 into labels and class probabilities over the original class ids.

    Label: normal_index where p_attack < threshold, otherwise the Stage 2 attack type mapped back to its
    original id. Probabilities: P(normal) = 1 - p, P(attack k) = p * q_k (rows sum to 1); they are used for
    AUC only, the label follows the threshold.
    """
    p = np.asarray(p_attack, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    original_ids = np.asarray(original_ids)
    if q.shape != (len(p), len(original_ids)):
        raise ValueError(f"Stage 2 probabilities have shape {q.shape}, expected {(len(p), len(original_ids))}")
    if not np.allclose(q.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("Stage 2 probability rows do not sum to 1")
    flagged = p >= threshold
    stage2_type = original_ids[np.argmax(q, axis=1)]
    pred = np.where(flagged, stage2_type, normal_index)
    proba = np.zeros((len(p), n_classes))
    proba[:, normal_index] = 1.0 - p
    proba[:, original_ids] = p[:, None] * q
    return pred, proba, flagged, stage2_type


def error_breakdown(y, flagged, stage2_type, class_names, normal_index):
    """Where the two-stage system goes wrong: missed by Stage 1, false alarms, wrong attack type."""
    y = np.asarray(y)
    flagged = np.asarray(flagged, dtype=bool)
    stage2_type = np.asarray(stage2_type)
    per_class = {}
    for c, name in enumerate(class_names):
        if c == normal_index:
            continue
        rows = y == c
        n = int(rows.sum())
        missed = int((rows & ~flagged).sum())
        wrong = int((rows & flagged & (stage2_type != c)).sum())
        correct = int((rows & flagged & (stage2_type == c)).sum())
        assert missed + wrong + correct == n

        def rate(k, n=n):
            return k / n if n else float("nan")

        per_class[name] = {
            "n": n,
            "missed_by_stage1": missed,
            "wrong_type": wrong,
            "correct": correct,
            "missed_rate": rate(missed),
            "wrong_type_rate": rate(wrong),
            "correct_rate": rate(correct),
        }
    normal_rows = y == normal_index
    false_alarm_rows = normal_rows & flagged
    n_normal = int(normal_rows.sum())
    types = {class_names[t]: int((stage2_type[false_alarm_rows] == t).sum()) for t in np.unique(stage2_type[false_alarm_rows])}
    return {
        "attack_classes": per_class,
        "normal": {
            "n": n_normal,
            "false_alarms": int(false_alarm_rows.sum()),
            "false_alarm_rate": int(false_alarm_rows.sum()) / n_normal if n_normal else float("nan"),
            "false_alarm_types": types,
        },
        "totals": {
            "alerts": int(flagged.sum()),
            "true_alerts": int((flagged & ~normal_rows).sum()),
            "false_alerts": int(false_alarm_rows.sum()),
            "attacks_missed": int((~flagged & ~normal_rows).sum()),
            "attacks_wrong_type": int(sum(v["wrong_type"] for v in per_class.values())),
        },
    }


def run_steps(steps):
    """Run (name, argv, log_path) steps one after another, each in its own process.

    Stops at the first non-zero exit. Returns None if all steps succeed, otherwise
    (name, exit_code, last_log_lines).
    """
    for name, argv, log_path in steps:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "w") as log:
            code = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT).returncode
        if code != 0:
            with open(log_path) as log:
                tail = "".join(log.readlines()[-15:])
            return name, code, tail
    return None


# ---------------------------------------------------------------- stage 1


def cmd_stage1(args):
    if "torch" in sys.modules:
        raise SystemExit("PyTorch is loaded in this process; Stage 1 (LightGBM) must run in its own process.")
    import joblib

    from All_models import build_and_train_model

    class_names, normal_index = load_dataset_meta(args.data_dir)
    X_train, X_val, X_test, y_train, y_val, y_test = load_artifacts(args.data_dir)
    yb_train, yb_val, yb_test = ((y != normal_index).astype(int) for y in (y_train, y_val, y_test))

    np.random.seed(args.seed)
    model, run_name, info, train_time = build_and_train_model(
        "lgbm", X_train, yb_train, X_val, yb_val, n_classes=2, seed=args.seed
    )
    if run_name != "lgbm":
        raise SystemExit(f"Expected LightGBM, got {run_name}")
    p_val = model.predict_proba(X_val)[:, 1]
    p_test = model.predict_proba(X_test)[:, 1]

    thr = select_threshold(yb_val, p_val, args.max_fpr)
    fnr05, fpr05 = binary_rates(yb_val, p_val, 0.5)
    thr.update({
        "val_fnr_at_0.5": fnr05,
        "val_fpr_at_0.5": fpr05,
        "n_val_normal": int((yb_val == 0).sum()),
        "n_val_attack": int((yb_val == 1).sum()),
    })
    print(
        f"[STAGE1] threshold {thr['threshold']:.6g} ({thr['rule']}) | val FNR {thr['val_fnr']:.4f} "
        f"FPR {thr['val_fpr']:.4f} (max {args.max_fpr})"
    )

    os.makedirs(args.out, exist_ok=True)
    joblib.dump(model, os.path.join(args.out, "model.joblib"))
    np.save(os.path.join(args.out, "p_attack_val.npy"), p_val)
    np.save(os.path.join(args.out, "p_attack_test.npy"), p_test)
    with open(os.path.join(args.out, "threshold.json"), "w") as f:
        json.dump(thr, f, indent=2)
    metrics = {"training_info": info, "train_time_s": train_time, "seed": args.seed}
    for split, yb, p in (("val", yb_val, p_val), ("test", yb_test, p_test)):
        proba = np.column_stack([1.0 - p, p])
        for name, t in (("at_threshold", thr["threshold"]), ("at_0.5", 0.5)):
            metrics[f"{split}_{name}"] = evaluate_predictions(
                yb, (p >= t).astype(int), proba, STAGE1_CLASS_NAMES, 0, split=f"{split} stage1 {name}", verbose=False
            )
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)


# ---------------------------------------------------------------- combine


def cmd_combine(args):
    class_names, normal_index = load_dataset_meta(args.data_dir)
    _, _, _, _, y_val, y_test = load_artifacts(args.data_dir)
    s1, s2 = os.path.join(args.seed_dir, "stage1"), args.stage2_run_dir
    with open(os.path.join(s1, "threshold.json")) as f:
        thr = json.load(f)
    with open(os.path.join(s2, "label_map.json")) as f:
        lmap = json.load(f)
    original_ids = lmap["original_ids"]
    if lmap.get("all_classes") or [class_names[i] for i in original_ids] != lmap["names"]:
        raise SystemExit("Stage 2 label map does not match this dataset's attack classes")
    attack_names = lmap["names"]

    out_dir = os.path.join(args.seed_dir, "combined")
    os.makedirs(out_dir, exist_ok=True)
    all_metrics, breakdowns, rows = {"threshold": thr}, {}, []
    for split, y in (("val", y_val), ("test", y_test)):
        p = np.load(os.path.join(s1, f"p_attack_{split}.npy"))
        q = np.load(os.path.join(s2, f"proba_{split}_all.npy"))
        if len(p) != len(y) or len(q) != len(y):
            raise SystemExit(f"Row count mismatch on {split}: labels {len(y)}, stage1 {len(p)}, stage2 {len(q)}")
        pred, proba, flagged, stage2_type = compose(p, q, original_ids, len(class_names), normal_index, thr["threshold"])

        yb = (y != normal_index).astype(int)
        attack_rows = y != normal_index
        to_stage2 = {orig: new for new, orig in enumerate(original_ids)}
        y_att = np.array([to_stage2[v] for v in y[attack_rows].tolist()], dtype=np.int64)
        views = {
            "end_to_end": evaluate_predictions(y, pred, proba, class_names, normal_index, split=f"{split} end-to-end", verbose=False),
            "stage1": evaluate_predictions(
                yb, flagged.astype(int), np.column_stack([1.0 - p, p]), STAGE1_CLASS_NAMES, 0,
                split=f"{split} stage1", verbose=False,
            ),
            "stage2_oracle": evaluate_predictions(
                y_att, np.argmax(q[attack_rows], axis=1), q[attack_rows], attack_names, None,
                split=f"{split} stage2 oracle", verbose=False,
            ),
        }
        bd = error_breakdown(y, flagged, stage2_type, class_names, normal_index)
        all_metrics[split], breakdowns[split] = views, bd
        if split == "test":
            np.save(os.path.join(out_dir, "pred_test.npy"), pred)
            np.save(os.path.join(out_dir, "proba_test.npy"), proba)
        for view, m in views.items():
            row = {
                "invocation_id": args.invocation_id,
                "config": args.config,
                "view": view,
                "seed": args.seed,
                "split": split,
                "threshold": thr["threshold"],
            }
            row.update({k: v for k, v in m.items() if k != "confusion_matrix"})
            if view == "end_to_end":
                row.update({f"n_{k}": v for k, v in bd["totals"].items()})
            rows.append(row)

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)
    with open(os.path.join(out_dir, "error_breakdown.json"), "w") as f:
        json.dump(breakdowns, f, indent=2)
    append_results_csv(args.results_csv, rows)

    e2e, bd = all_metrics["test"]["end_to_end"], breakdowns["test"]
    print(
        f"[COMBINED test] macro-F1 {e2e['macro_f1']:.4f} | MCC {e2e['mcc']:.4f} | attack FNR {e2e['bin_fnr']:.4f} "
        f"| false-alarm rate {e2e['bin_fpr']:.4f} | alerts {bd['totals']['alerts']} "
        f"(false {bd['totals']['false_alerts']}) | missed {bd['totals']['attacks_missed']} "
        f"| wrong type {bd['totals']['attacks_wrong_type']}"
    )
    for name, v in bd["attack_classes"].items():
        print(f"  {name:20s} n={v['n']:6d} missed={v['missed_rate']:.3f} wrong type={v['wrong_type_rate']:.3f}")


# ---------------------------------------------------------------- orchestrator


def summary_headlines(class_names, attack_names):
    return {
        "end_to_end": ["accuracy", "macro_f1", "mcc", "macro_auc", "bin_fnr", "bin_fpr"]
        + [f"{c}_recall" for c in class_names] + [f"{c}_fnr" for c in class_names],
        "stage1": ["threshold", "bin_fnr", "bin_fpr", "bin_f1", "macro_auc"],
        "stage2_oracle": ["macro_f1", "mcc"] + [f"{c}_recall" for c in attack_names] + [f"{c}_fnr" for c in attack_names],
    }


def write_summary(results_csv, invocation_id, headlines, path):
    df = pd.read_csv(results_csv)
    df = df[df["invocation_id"].astype(str) == str(invocation_id)]
    parts = []
    for view, cols in headlines.items():
        sub = df[df["view"] == view]
        cols = [c for c in cols if c in sub.columns]
        if sub.empty or not cols:
            continue
        agg = sub.groupby(["config", "view", "split"])[cols].agg(["mean", "std"])
        agg.columns = [f"{m}_{s}" for m, s in agg.columns]
        agg.insert(0, "n_seeds", sub.groupby(["config", "view", "split"]).size())
        parts.append(agg)
    summary = pd.concat(parts, sort=False)
    summary.to_csv(path)
    return summary


def cmd_run(args):
    output_dir = args.output_dir or os.path.join(args.data_dir, "outputs", "two_stage")
    os.makedirs(output_dir, exist_ok=True)
    config = f"lgbm__tabnet_{args.resample}"
    invocation_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    results_csv = os.path.join(output_dir, "results.csv")
    py, here, stage2_py = sys.executable, os.path.abspath(__file__), os.path.join(BASE_DIR, "stage2.py")

    for seed in args.seeds:
        seed_dir = os.path.join(output_dir, config, f"seed{seed}")
        stage2_dir = os.path.join(seed_dir, "stage2")
        stage2_run_dir = os.path.join(stage2_dir, "runs", f"tabnet_{args.resample}", f"seed{seed}")
        print(f"\n==================== Two-stage {config} | seed={seed} ====================")
        steps = [
            ("stage1", [py, here, "stage1", "--data-dir", args.data_dir, "--seed", str(seed),
                        "--out", os.path.join(seed_dir, "stage1"), "--max-fpr", str(args.max_fpr)],
             os.path.join(seed_dir, "stage1.log")),
            ("stage2", [py, stage2_py, "--data-dir", args.data_dir, "--model", "tabnet", "--resample", args.resample,
                        "--seeds", str(seed), "--output-dir", stage2_dir, "--max-epochs", str(args.max_epochs),
                        "--patience", str(args.patience), "--device", args.device, "--save-all-proba", "--quiet"]
             + (["--params", args.params] if args.params else []),
             os.path.join(seed_dir, "stage2.log")),
            ("combine", [py, here, "combine", "--data-dir", args.data_dir, "--seed-dir", seed_dir,
                         "--stage2-run-dir", stage2_run_dir, "--seed", str(seed), "--config", config,
                         "--invocation-id", invocation_id, "--results-csv", results_csv],
             os.path.join(seed_dir, "combine.log")),
        ]
        failed = run_steps(steps)
        if failed:
            name, code, tail = failed
            raise SystemExit(f"Step '{name}' failed with exit code {code} (seed {seed}). Last log lines:\n{tail}")
        with open(os.path.join(seed_dir, "stage1.log")) as f:
            print("".join(line for line in f if line.startswith("[STAGE1]")), end="")
        with open(os.path.join(seed_dir, "combine.log")) as f:
            print("".join(line for line in f if line.startswith(("[COMBINED", "  "))), end="")

    class_names, normal_index = load_dataset_meta(args.data_dir)
    attack_names = [c for i, c in enumerate(class_names) if i != normal_index]
    summary_path = os.path.join(output_dir, f"summary_{invocation_id}.csv")
    write_summary(results_csv, invocation_id, summary_headlines(class_names, attack_names), summary_path)
    print(f"\nSaved summary to {summary_path}; all runs appended to {results_csv}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p1 = sub.add_parser("stage1", help="Train Stage 1 (LightGBM) and choose the threshold on validation.")
    p1.add_argument("--data-dir", required=True)
    p1.add_argument("--seed", type=int, required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--max-fpr", type=float, default=0.01)

    pc = sub.add_parser("combine", help="Combine saved Stage 1 and Stage 2 outputs and evaluate.")
    pc.add_argument("--data-dir", required=True)
    pc.add_argument("--seed-dir", required=True)
    pc.add_argument("--stage2-run-dir", required=True)
    pc.add_argument("--seed", type=int, required=True)
    pc.add_argument("--config", required=True)
    pc.add_argument("--invocation-id", required=True)
    pc.add_argument("--results-csv", required=True)

    pr = sub.add_parser("run", help="Run stage1, stage2 and combine for each seed, each in its own process.")
    pr.add_argument("--data-dir", required=True)
    pr.add_argument("--resample", default="kmeans_smote", choices=RESAMPLE_METHODS)
    pr.add_argument("--seeds", type=int, nargs="+", default=[42])
    pr.add_argument("--max-fpr", type=float, default=0.01, help="False-alarm budget on validation for the threshold.")
    pr.add_argument("--max-epochs", type=int, default=100)
    pr.add_argument("--patience", type=int, default=10)
    pr.add_argument("--device", default="cpu")
    pr.add_argument("--output-dir", default=None, help="Default: <data-dir>/outputs/two_stage")
    pr.add_argument("--params", default=None, help="Stage 2 parameter file passed to stage2.py (tuned TabNet settings).")

    args = parser.parse_args()
    {"stage1": cmd_stage1, "combine": cmd_combine, "run": cmd_run}[args.command](args)


if __name__ == "__main__":
    main()
