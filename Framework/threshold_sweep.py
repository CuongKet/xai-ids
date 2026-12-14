#!/usr/bin/env python
"""Stage 1 threshold sweep: missed attacks vs false alarms of the two-stage system.

Reuses the saved outputs of `two_stage.py run` (Stage 1 P(attack) and Stage 2 probabilities for every val and
test row); no model is loaded or trained. For each false-alarm budget the threshold is chosen on validation
with the same rule as the two-stage runner and then applied to the test split.

--run-dir is a configuration folder (`.../lgbm__tabnet_<resample>`, holding seed<seed>/ folders) or a
two-stage output folder that holds exactly one configuration folder.

Outputs (default <run-dir>/sweep): sweep.csv (one row per budget x seed x split), sweep_summary.csv
(mean ± std per budget and split), sweep.png (FNR against test false-alarm rate).

Example:
    .venv/bin/python Framework/threshold_sweep.py --data-dir Framework/data/nsl_none \
        --run-dir Framework/data/nsl_none/outputs/p4/e3/two_stage
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from All_models import evaluate_predictions, load_dataset_meta, load_split_labels  # noqa: E402
from two_stage import compose, select_threshold  # noqa: E402

DEFAULT_BUDGETS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
RARE_SHARE = 0.05


def find_config_dir(run_dir):
    """The folder holding seed<seed>/ folders: run_dir itself or its only configuration subfolder."""
    if glob.glob(os.path.join(run_dir, "seed*", "stage1")):
        return run_dir
    candidates = sorted(d for d in glob.glob(os.path.join(run_dir, "*")) if glob.glob(os.path.join(d, "seed*", "stage1")))
    if len(candidates) != 1:
        raise SystemExit(f"{run_dir}: expected one configuration folder with seed*/stage1, found {len(candidates)}")
    return candidates[0]


def rare_attack_classes(y_train, class_names, normal_index, share=RARE_SHARE):
    """Attack classes with fewer than `share` of the attack training rows."""
    counts = np.bincount(np.asarray(y_train), minlength=len(class_names))
    n_attack = counts.sum() - counts[normal_index]
    return [c for i, c in enumerate(class_names) if i != normal_index and counts[i] < share * n_attack]


def sweep_seed(y_by_split, p_by_split, q_by_split, original_ids, class_names, normal_index, budgets):
    """Rows for one seed: per budget, the validation-chosen threshold evaluated on val and test."""
    yb_val = (y_by_split["val"] != normal_index).astype(int)
    rows = []
    for budget in budgets:
        thr = select_threshold(yb_val, p_by_split["val"], budget)
        for split in ("val", "test"):
            y = y_by_split[split]
            pred, proba, _, _ = compose(
                p_by_split[split], q_by_split[split], original_ids, len(class_names), normal_index, thr["threshold"]
            )
            m = evaluate_predictions(y, pred, proba, class_names, normal_index, split=split, verbose=False, report=False)
            row = {"budget": budget, "split": split, "threshold": thr["threshold"], "rule": thr["rule"]}
            row.update({k: v for k, v in m.items() if k != "confusion_matrix"})
            rows.append(row)
    return rows


def load_seed(seed_dir):
    s1 = os.path.join(seed_dir, "stage1")
    runs = glob.glob(os.path.join(seed_dir, "stage2", "runs", "*", "seed*"))
    if len(runs) != 1:
        raise SystemExit(f"{seed_dir}: expected one Stage 2 run folder, found {len(runs)}")
    with open(os.path.join(runs[0], "label_map.json")) as f:
        lmap = json.load(f)
    p = {s: np.load(os.path.join(s1, f"p_attack_{s}.npy")) for s in ("val", "test")}
    q = {s: np.load(os.path.join(runs[0], f"proba_{s}_all.npy")) for s in ("val", "test")}
    return p, q, lmap


def plot_sweep(summary, rare, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    test = summary[summary["split"] == "test"].sort_values("budget")
    val = summary[summary["split"] == "val"].sort_values("budget")
    fig, ax = plt.subplots(figsize=(7, 5))
    series = [("All attacks", "bin_fnr")] + [(c, f"{c}_fnr") for c in rare]
    for i, (label, col) in enumerate(series):
        if f"{col}_mean" not in test:
            continue
        color = f"C{i}"
        ax.errorbar(test["bin_fpr_mean"], test[f"{col}_mean"], yerr=test[f"{col}_std"].fillna(0), marker="o",
                    color=color, label=f"{label} (test)", capsize=2)
        ax.plot(val["bin_fpr_mean"], val[f"{col}_mean"], linestyle="none", marker="o", markerfacecolor="none",
                color=color, label=f"{label} (validation)")
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlabel("False-alarm rate (normal rows flagged)")
    ax.set_ylabel("Miss rate (FNR)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--budgets", type=float, nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument("--output-dir", default=None, help="Default: <run-dir>/sweep")
    args = parser.parse_args()

    config_dir = find_config_dir(args.run_dir)
    out = args.output_dir or os.path.join(args.run_dir, "sweep")
    os.makedirs(out, exist_ok=True)
    class_names, normal_index = load_dataset_meta(args.data_dir)
    y = {s: load_split_labels(args.data_dir, f"Y_{s}.pkl") for s in ("val", "test")}
    rare = rare_attack_classes(load_split_labels(args.data_dir, "Y_train.pkl"), class_names, normal_index)

    rows = []
    seed_dirs = sorted(glob.glob(os.path.join(config_dir, "seed*")))
    for seed_dir in seed_dirs:
        seed = int(re.sub(r"\D", "", os.path.basename(seed_dir)))
        p, q, lmap = load_seed(seed_dir)
        if [class_names[i] for i in lmap["original_ids"]] != lmap["names"]:
            raise SystemExit(f"{seed_dir}: label map does not match this dataset")
        for r in sweep_seed(y, p, q, lmap["original_ids"], class_names, normal_index, args.budgets):
            rows.append({"config": os.path.basename(config_dir), "seed": seed, **r})
        print(f"[SWEEP] {seed_dir}: {len(args.budgets)} budgets")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "sweep.csv"), index=False)
    cols = ["threshold", "bin_fnr", "bin_fpr", "macro_f1", "mcc"] + [f"{c}_fnr" for c in class_names if f"{c}_fnr" in df]
    summary = df.groupby(["budget", "split"])[cols].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.insert(0, "n_seeds", df.groupby(["budget", "split"]).size())
    summary = summary.reset_index()
    summary.to_csv(os.path.join(out, "sweep_summary.csv"), index=False)
    with open(os.path.join(out, "rare_classes.json"), "w") as f:
        json.dump({"rare_share": RARE_SHARE, "rare_classes": rare}, f, indent=2)
    plot_sweep(summary, rare, os.path.join(out, "sweep.png"), f"Threshold sweep: {os.path.basename(config_dir)}")

    for _, r in summary[summary["split"] == "test"].iterrows():
        print(f"budget {r['budget']:<6g} test FPR {r['bin_fpr_mean']:.4f} FNR {r['bin_fnr_mean']:.4f} "
              f"macro-F1 {r['macro_f1_mean']:.4f}")
    print(f"Rare attack classes (< {RARE_SHARE:.0%} of attack training rows): {rare}")
    print(f"Saved {out}/sweep.csv, sweep_summary.csv, sweep.png")


if __name__ == "__main__":
    main()
