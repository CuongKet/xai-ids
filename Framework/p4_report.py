#!/usr/bin/env python
"""Selection rules, tables and figures for experiments E1-E4.

Every choice uses validation rows only. A tie set is anchored on the best candidate: every candidate whose
mean is within one standard deviation (over seeds) of the best mean; a missing standard deviation (one seed)
counts as 0. Within the tie set the secondary criteria decide.

  choose-e1  Stage 1 model: lowest mean validation FNR at the validation-chosen threshold; ties -> higher
             mean validation AUC -> lower prediction time per 1,000 rows -> model name.
  choose-e2  Stage 2 resampling option for TabNet: highest mean validation macro-F1 (attack rows only);
             ties -> the simpler option (none < smote < kmeans_smote).
  choose-p0  single-stage reference from the P0 runs: highest mean validation macro-F1; ties -> higher mean
             validation MCC -> model name.
  tables     CSV + Markdown tables for E1-E4 (mean ± std; support next to per-class metrics; classes with
             fewer than 20 test rows marked *).
  figures    E3 confusion matrices (test, summed over seeds, row-normalised, counts in the cells).

Layout under --p4-dir (default <data-dir>/outputs/p4): e1/, e2_tune/, e2/, e3/two_stage/, e3/single_tabnet/,
e4/, report/.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from All_models import load_dataset_meta  # noqa: E402

RESAMPLE_ORDER = ["none", "smote", "kmeans_smote"]
SMALL_CLASS = 20


# ---------------------------------------------------------------- pure helpers


def latest_rows(df, keys):
    """Keep the rows of the most recent invocation for each key combination (re-runs append to results.csv)."""
    if "invocation_id" not in df.columns:
        return df
    df = df.copy()
    df["_inv"] = df["invocation_id"].astype(str)
    last = df.groupby(keys)["_inv"].transform("max")
    return df[df["_inv"] == last].drop(columns="_inv")


def seed_stats(df, group, cols):
    """Mean and std over seeds per group; columns `<col>_mean`, `<col>_std`, plus `n_seeds`."""
    agg = df.groupby(group)[cols].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg.insert(0, "n_seeds", df.groupby(group).size())
    return agg.reset_index()


def tie_set(stats, col, higher_is_better):
    """Candidates within one std of the best mean (std of the best candidate; NaN std counts as 0)."""
    means = stats[f"{col}_mean"]
    best = stats.loc[means.idxmax() if higher_is_better else means.idxmin()]
    width = best[f"{col}_std"]
    width = 0.0 if pd.isna(width) else float(width)
    if higher_is_better:
        return stats[means >= best[f"{col}_mean"] - width]
    return stats[means <= best[f"{col}_mean"] + width]


def choose_e1(stats):
    """stats: one row per model with thr_bin_fnr_*, macro_auc_*, pred_ms_per_1k_* (validation)."""
    ties = tie_set(stats, "thr_bin_fnr", higher_is_better=False)
    ties = ties.assign(_auc=-ties["macro_auc_mean"]).sort_values(["_auc", "pred_ms_per_1k_mean", "model"])
    return ties.iloc[0]["model"], sorted(ties["model"].tolist())


def choose_e2(stats):
    """stats: one row per resampling option (column `resample`) with macro_f1_* (validation)."""
    ties = tie_set(stats, "macro_f1", higher_is_better=True)
    order = ties["resample"].map(RESAMPLE_ORDER.index)
    winner = ties.loc[order.idxmin(), "resample"]
    return winner, sorted(ties["resample"].tolist(), key=RESAMPLE_ORDER.index)


def choose_p0(stats):
    """stats: one row per model with macro_f1_* and mcc_* (validation)."""
    ties = tie_set(stats, "macro_f1", higher_is_better=True)
    ties = ties.assign(_mcc=-ties["mcc_mean"]).sort_values(["_mcc", "model"])
    return ties.iloc[0]["model"], sorted(ties["model"].tolist())


def fmt(mean, std, digits=4):
    if pd.isna(mean):
        return "–"
    return f"{mean:.{digits}f}" + ("" if pd.isna(std) else f" ± {std:.{digits}f}")


def markdown_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def class_label(name, support):
    """Column label with the class size; classes with fewer than SMALL_CLASS rows are marked *."""
    n = int(round(support)) if not pd.isna(support) else 0
    return f"{name} (n={n}{'*' if n < SMALL_CLASS else ''})"


# ---------------------------------------------------------------- choices


def _read(path):
    if not os.path.exists(path):
        raise SystemExit(f"Missing {path}")
    return pd.read_csv(path)


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    print(f"Saved {path}")


def e1_stats(p4_dir, split="val"):
    df = latest_rows(_read(os.path.join(p4_dir, "e1", "results.csv")), ["model", "seed", "split"])
    cols = ["thr_bin_fnr", "thr_bin_fpr", "thr_bin_f1", "bin_fnr", "bin_fpr", "macro_auc", "pred_ms_per_1k",
            "train_time_s"]
    return seed_stats(df[df["split"] == split], "model", cols)


def cmd_choose_e1(args):
    stats = e1_stats(args.p4_dir)
    winner, ties = choose_e1(stats)
    _write_json(os.path.join(args.p4_dir, "e1", "choice.json"), {
        "rule": "lowest mean val FNR at the val-chosen threshold; ties within the best model's std -> "
                "higher val AUC -> lower pred_ms_per_1k -> name",
        "winner": winner, "tie_set": ties, "stage1_used_in_e3": "lgbm",
        "table": stats.to_dict(orient="records"),
    })
    print(f"E1 choice: {winner} (tie set {ties}); E3 uses lgbm")


def e2_stats(p4_dir, split="val"):
    df = latest_rows(_read(os.path.join(p4_dir, "e2", "results.csv")), ["model", "seed", "split"])
    df = df[(df["split"] == split) & df["model"].str.startswith("tabnet_")]
    return seed_stats(df, "resample", ["macro_f1", "mcc"])


def cmd_choose_e2(args):
    stats = e2_stats(args.p4_dir)
    winner, ties = choose_e2(stats)
    params = os.path.join(args.p4_dir, "e2_tune", f"best_{winner}.json")
    _write_json(os.path.join(args.p4_dir, "e2", "choice.json"), {
        "rule": "highest mean val macro-F1 (attack rows); ties within the best option's std -> none < smote < "
                "kmeans_smote",
        "resample": winner, "params": os.path.abspath(params), "tie_set": ties,
        "table": stats.to_dict(orient="records"),
    })
    print(f"E2 choice: {winner} (tie set {ties})")


def p0_rows(p0_results):
    return latest_rows(_read(p0_results), ["model", "seed", "split"])


def cmd_choose_p0(args):
    df = p0_rows(args.p0_results)
    stats = seed_stats(df[df["split"] == "val"], "model", ["macro_f1", "mcc"])
    winner, ties = choose_p0(stats)
    _write_json(os.path.join(args.p4_dir, "e3", "p0_choice.json"), {
        "rule": "highest mean val macro-F1; ties within the best model's std -> higher val MCC -> name",
        "model": winner, "tie_set": ties, "p0_results": os.path.abspath(args.p0_results),
        "table": stats.to_dict(orient="records"),
    })
    print(f"P0 reference: {winner} (tie set {ties})")


# ---------------------------------------------------------------- tables


def _per_class(stats, names, metric):
    out = {}
    for c in names:
        if f"{c}_{metric}_mean" in stats:
            # every row describes the same split, so the class size is the same in each row
            support = stats[f"{c}_support_mean"].max() if f"{c}_support_mean" in stats else np.nan
            label = class_label(c, support)
            out[f"{label} {metric.upper()}"] = [fmt(m, s) for m, s in zip(stats[f"{c}_{metric}_mean"], stats[f"{c}_{metric}_std"])]
    return out


def _save_table(out_dir, name, table, title, notes=()):
    table.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    return f"## {title}\n\n" + "".join(f"{n}\n\n" for n in notes) + markdown_table(table) + "\n"


def table_e1(p4_dir, out_dir):
    parts = []
    for split in ("val", "test"):
        s = e1_stats(p4_dir, split)
        parts.append(pd.DataFrame({
            "model": s["model"], "split": split, "seeds": s["n_seeds"],
            "FNR @thr": [fmt(m, d) for m, d in zip(s["thr_bin_fnr_mean"], s["thr_bin_fnr_std"])],
            "FPR @thr": [fmt(m, d) for m, d in zip(s["thr_bin_fpr_mean"], s["thr_bin_fpr_std"])],
            "F1 @thr": [fmt(m, d) for m, d in zip(s["thr_bin_f1_mean"], s["thr_bin_f1_std"])],
            "FNR @0.5": [fmt(m, d) for m, d in zip(s["bin_fnr_mean"], s["bin_fnr_std"])],
            "FPR @0.5": [fmt(m, d) for m, d in zip(s["bin_fpr_mean"], s["bin_fpr_std"])],
            "AUC": [fmt(m, d) for m, d in zip(s["macro_auc_mean"], s["macro_auc_std"])],
            "train s": [fmt(m, d, 1) for m, d in zip(s["train_time_s_mean"], s["train_time_s_std"])],
            "pred ms/1k rows": [fmt(m, d, 2) for m, d in zip(s["pred_ms_per_1k_mean"], s["pred_ms_per_1k_std"])],
        }))
    return _save_table(out_dir, "e1_stage1", pd.concat(parts), "E1: Stage 1 candidates (attack vs normal)",
                       ["Threshold chosen on validation under the false-alarm budget (@thr); @0.5 for reference."])


def table_e2(p4_dir, out_dir, class_names, normal_index):
    df = latest_rows(_read(os.path.join(p4_dir, "e2", "results.csv")), ["model", "seed", "split"])
    attack = [c for i, c in enumerate(class_names) if i != normal_index]
    cols = ["macro_f1", "mcc"] + [f"{c}_{m}" for c in attack for m in ("recall", "f1", "fnr", "support")]
    sections = []
    for split in ("val", "test"):
        s = seed_stats(df[df["split"] == split], "model", [c for c in cols if c in df])
        t = pd.DataFrame({"model": s["model"], "seeds": s["n_seeds"],
                          "macro-F1": [fmt(m, d) for m, d in zip(s["macro_f1_mean"], s["macro_f1_std"])],
                          "MCC": [fmt(m, d) for m, d in zip(s["mcc_mean"], s["mcc_std"])]})
        for k, v in _per_class(s, attack, "fnr").items():
            t[k] = v
        sections.append(_save_table(out_dir, f"e2_stage2_{split}", t, f"E2: Stage 2 setups, attack rows only ({split})"))
    return "\n".join(sections)


def table_e3(p4_dir, out_dir, data_dir, class_names, normal_index, p0_results):
    headline = ["macro_f1", "mcc", "macro_auc", "bin_fnr", "bin_fpr"]
    per_class = [f"{c}_{m}" for c in class_names for m in ("fnr", "support")]
    frames = []
    ts = latest_rows(_read(os.path.join(p4_dir, "e3", "two_stage", "results.csv")), ["config", "view", "seed", "split"])
    ts = ts[ts["view"] == "end_to_end"].assign(system=lambda d: "two-stage " + d["config"])
    frames.append(ts)
    st = latest_rows(_read(os.path.join(p4_dir, "e3", "single_tabnet", "results.csv")), ["model", "seed", "split"])
    frames.append(st.assign(system=lambda d: "single-stage " + d["model"]))
    notes = []
    choice_path = os.path.join(p4_dir, "e3", "p0_choice.json")
    if p0_results and os.path.exists(choice_path):
        with open(choice_path) as f:
            p0_model = json.load(f)["model"]
        p0 = p0_rows(p0_results)
        frames.append(p0[p0["model"] == p0_model].assign(system=f"P0 {p0_model}"))
        notes.append(f"P0 reference: `{p0_model}` from `{p0_results}`, chosen on validation macro-F1.")
        if os.path.commonpath([os.path.abspath(p0_results), os.path.abspath(data_dir)]) != os.path.abspath(data_dir):
            notes.append("The P0 runs used a different preprocessed copy of this dataset (another data folder), so "
                         "their training data differ from the two-stage and single-stage runs; the test rows are the "
                         "same only if both copies use the same test split.")
    df = pd.concat(frames, sort=False)
    test = df[df["split"] == "test"]
    s = seed_stats(test, "system", [c for c in headline + per_class if c in test])
    t = pd.DataFrame({"system": s["system"], "seeds": s["n_seeds"]})
    for c, label in zip(headline, ["macro-F1", "MCC", "AUC", "attack FNR", "false-alarm rate"]):
        t[label] = [fmt(m, d) for m, d in zip(s[f"{c}_mean"], s[f"{c}_std"])]
    attack = [c for i, c in enumerate(class_names) if i != normal_index]
    for k, v in _per_class(s, attack, "fnr").items():
        t[k] = v
    bd_cols = [c for c in ts.columns if c.startswith("n_")]
    if bd_cols:
        b = seed_stats(ts[ts["split"] == "test"], "system", bd_cols)
        b.to_csv(os.path.join(out_dir, "e3_error_breakdown.csv"), index=False)
    return _save_table(out_dir, "e3_systems", t, "E3: two-stage vs single-stage (test, end to end)", notes)


def table_e4(p4_dir, out_dir, normal_name):
    s = _read(os.path.join(p4_dir, "e4", "sweep_summary.csv"))
    fnr_cols = [c[:-5] for c in s.columns
                if c.endswith("_fnr_mean") and c not in ("bin_fnr_mean", f"{normal_name}_fnr_mean")]
    t = pd.DataFrame({"budget": s["budget"], "split": s["split"],
                      "threshold": [fmt(m, d, 5) for m, d in zip(s["threshold_mean"], s["threshold_std"])],
                      "false-alarm rate": [fmt(m, d) for m, d in zip(s["bin_fpr_mean"], s["bin_fpr_std"])],
                      "attack FNR": [fmt(m, d) for m, d in zip(s["bin_fnr_mean"], s["bin_fnr_std"])],
                      "macro-F1": [fmt(m, d) for m, d in zip(s["macro_f1_mean"], s["macro_f1_std"])]})
    for c in fnr_cols:
        t[c.replace("_fnr", " FNR")] = [fmt(m, d) for m, d in zip(s[f"{c}_mean"], s[f"{c}_std"])]
    return _save_table(out_dir, "e4_sweep", t.sort_values(["split", "budget"]), "E4: threshold sweep",
                       ["Threshold chosen on validation for each false-alarm budget, then applied to test."])


def cmd_tables(args):
    out_dir = os.path.join(args.p4_dir, "report")
    os.makedirs(out_dir, exist_ok=True)
    class_names, normal_index = load_dataset_meta(args.data_dir)
    sections = [f"# Experiments E1–E4: {args.data_dir}\n"]
    for name, fn in (
        ("E1", lambda: table_e1(args.p4_dir, out_dir)),
        ("E2", lambda: table_e2(args.p4_dir, out_dir, class_names, normal_index)),
        ("E3", lambda: table_e3(args.p4_dir, out_dir, args.data_dir, class_names, normal_index, args.p0_results)),
        ("E4", lambda: table_e4(args.p4_dir, out_dir, class_names[normal_index])),
    ):
        try:
            sections.append(fn())
        except SystemExit as exc:
            sections.append(f"## {name}\n\nNot available: {exc}\n")
    for label, path in (("E1 choice", ("e1", "choice.json")), ("E2 choice", ("e2", "choice.json")),
                        ("P0 reference", ("e3", "p0_choice.json"))):
        full = os.path.join(args.p4_dir, *path)
        if os.path.exists(full):
            with open(full) as f:
                c = json.load(f)
            sections.append(f"- **{label}:** {c.get('winner') or c.get('resample') or c.get('model')} "
                            f"(tie set {c.get('tie_set')}); rule: {c['rule']}")
    md = os.path.join(out_dir, "tables.md")
    with open(md, "w") as f:
        f.write("\n".join(sections) + "\n")
    print(f"Saved {md}")


# ---------------------------------------------------------------- figures


def _summed_confusion(paths, getter):
    mats = []
    for p in paths:
        with open(p) as f:
            mats.append(np.asarray(getter(json.load(f))))
    return np.sum(mats, axis=0) if mats else None


def e3_confusions(p4_dir, p0_results):
    out = {}
    ts = sorted(glob.glob(os.path.join(p4_dir, "e3", "two_stage", "*", "seed*", "combined", "metrics.json")))
    out["Two-stage"] = (_summed_confusion(ts, lambda m: m["test"]["end_to_end"]["confusion_matrix"]), len(ts))
    st = sorted(glob.glob(os.path.join(p4_dir, "e3", "single_tabnet", "runs", "*", "seed*", "metrics.json")))
    out["Single-stage TabNet"] = (_summed_confusion(st, lambda m: m["test"]["confusion_matrix"]), len(st))
    choice = os.path.join(p4_dir, "e3", "p0_choice.json")
    if p0_results and os.path.exists(choice):
        with open(choice) as f:
            model = json.load(f)["model"]
        p0 = sorted(glob.glob(os.path.join(os.path.dirname(p0_results), "runs", model, "seed*", "metrics.json")))
        out[f"P0 {model}"] = (_summed_confusion(p0, lambda m: m["test"]["confusion_matrix"]), len(p0))
    return {k: v for k, v in out.items() if v[0] is not None}


def cmd_figures(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    class_names, _ = load_dataset_meta(args.data_dir)
    mats = e3_confusions(args.p4_dir, args.p0_results)
    if not mats:
        raise SystemExit("No E3 confusion matrices found")
    out_dir = os.path.join(args.p4_dir, "report")
    os.makedirs(out_dir, exist_ok=True)
    n = len(class_names)
    fig, axes = plt.subplots(1, len(mats), figsize=(4.2 * len(mats), 4.2), squeeze=False)
    for ax, (title, (cm, n_seeds)) in zip(axes[0], mats.items()):
        rows = cm.sum(axis=1, keepdims=True)
        norm = np.divide(cm, rows, out=np.zeros_like(cm, dtype=float), where=rows > 0)
        ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{norm[i, j]:.2f}\n{int(cm[i, j])}", ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(n), class_names, rotation=45, ha="right", fontsize=7)
        ax.set_yticks(range(n), class_names, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{title} ({n_seeds} seeds)", fontsize=9)
    fig.tight_layout()
    path = os.path.join(out_dir, "e3_confusion.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["choose-e1", "choose-e2", "choose-p0", "tables", "figures"])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--p4-dir", default=None, help="Default: <data-dir>/outputs/p4")
    parser.add_argument("--p0-results", default=None, help="results.csv of the P0 single-stage runs")
    args = parser.parse_args()
    args.p4_dir = args.p4_dir or os.path.join(args.data_dir, "outputs", "p4")
    if args.command == "choose-p0" and not args.p0_results:
        parser.error("choose-p0 needs --p0-results")
    {
        "choose-e1": cmd_choose_e1,
        "choose-e2": cmd_choose_e2,
        "choose-p0": cmd_choose_p0,
        "tables": cmd_tables,
        "figures": cmd_figures,
    }[args.command](args)


if __name__ == "__main__":
    main()
