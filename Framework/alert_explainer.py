"""
Per-alert explanation bundle for the two-stage IDS (Stage 1 LightGBM filter, Stage 2 TabNet attack type).

For every test record that Stage 1 flags as an attack (P(attack) >= threshold), the bundle explains why it
was flagged (Stage 1: TreeSHAP for every alert, LIME on selected alerts) and why it got its attack type
(Stage 2: TabNet attention masks for every alert, LIME on selected alerts), adds the
`low_stage2_confidence` flag (cut-off chosen on validation only), a one-sentence summary and timings, and
writes an HTML report for a sample of alerts.

It works on the output folder of an existing `two_stage.py run`; no model is retrained. The saved models are
reloaded and must reproduce the saved probabilities. LightGBM and PyTorch never run in one process: `run`
executes the steps below as separate processes, exchanging arrays through files.

    select  alerts, report sample and LIME rows (no model)
    stage1  TreeSHAP + LIME for Stage 1 (LightGBM only)
    stage2  masks + LIME for Stage 2 (PyTorch only)
    bundle  alerts.jsonl, flag, false alarms, summaries, timing, report.html (no model)

Explanations use real data only: LIME statistics come from real training rows (Stage 2: real attack rows,
never resampled), and every explained alert is a real test row. Feature values are reported as percentiles
of the real training rows, because the fitted scalers were not saved during preprocessing.

Example:
    .venv/bin/python Framework/alert_explainer.py run --run-dir Framework/data/nsl_none/outputs/two_stage \
        --data-dir Framework/data/nsl_none
"""

import argparse
import base64
import glob
import html
import io
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from All_models import load_artifacts, load_dataset_meta, load_split_labels  # noqa: E402
from threshold_sweep import find_config_dir, rare_attack_classes  # noqa: E402
from two_stage import run_steps  # noqa: E402

DESCRIPTIONS_PATH = os.path.join(BASE_DIR, "feature_descriptions.json")
FLAG_QUANTILE = 0.05
FLAG_MIN_ROWS = 20
HIGH_PCT, LOW_PCT = 0.90, 0.10
CATEGORIES = ("false_alarm", "rare_class", "correct", "wrong_type")
PROBA_TOL_STAGE1 = 1e-9
PROBA_TOL_STAGE2 = 1e-5


# ---------------------------------------------------------------- pure helpers


def select_alerts(p_attack, threshold):
    """Positions of the rows Stage 1 flags (same `>=` rule as two_stage.compose)."""
    return np.flatnonzero(np.asarray(p_attack) >= threshold)


def alert_categories(y_true, stage2_type, normal_index, rare_ids):
    """Category of each alert: false_alarm, rare_class (true rare attack), correct or wrong_type."""
    y_true, stage2_type = np.asarray(y_true), np.asarray(stage2_type)
    cats = np.where(stage2_type == y_true, "correct", "wrong_type").astype(object)
    cats[np.isin(y_true, list(rare_ids))] = "rare_class"
    cats[y_true == normal_index] = "false_alarm"
    return cats


def sample_alerts(categories, n, seed):
    """Seeded report sample: about n/4 alerts per category; short categories are filled from the others.

    Returns {position in the alert list: category}, positions sorted.
    """
    categories = np.asarray(categories, dtype=object)
    rng = np.random.default_rng(seed)
    pools = {c: list(rng.permutation(np.flatnonzero(categories == c))) for c in CATEGORIES}
    n = min(n, len(categories))
    quotas = [n // len(CATEGORIES) + (1 if i < n % len(CATEGORIES) else 0) for i in range(len(CATEGORIES))]
    chosen = {}
    for c, q in zip(CATEGORIES, quotas):
        take, pools[c] = pools[c][:q], pools[c][q:]
        chosen.update({int(i): c for i in take})
    for c in CATEGORIES:
        while len(chosen) < n and pools[c]:
            chosen[int(pools[c].pop(0))] = c
    return dict(sorted(chosen.items()))


def flag_cutoff(top_proba_correct, quantile=FLAG_QUANTILE, min_rows=FLAG_MIN_ROWS):
    """Cut-off from validation: the `quantile` of Stage 2's top probability on correctly typed attack alerts.
    None when fewer than `min_rows` such alerts exist (no flag)."""
    top = np.asarray(top_proba_correct, dtype=np.float64)
    if len(top) < min_rows:
        return None
    return float(np.quantile(top, quantile))


def apply_flag(top_proba, cutoff):
    top = np.asarray(top_proba, dtype=np.float64)
    return np.zeros(len(top), dtype=bool) if cutoff is None else top < cutoff


def evaluate_flag(flag, y_true, normal_index, class_names):
    """Flag against true false alarms: counts, precision, recall; flag rate on true attacks, per type."""
    flag, y_true = np.asarray(flag, dtype=bool), np.asarray(y_true)
    false_alarm = y_true == normal_index
    tp, fp = int((flag & false_alarm).sum()), int((flag & ~false_alarm).sum())
    fn, tn = int((~flag & false_alarm).sum()), int((~flag & ~false_alarm).sum())
    attack = ~false_alarm
    per_type = {}
    for c, name in enumerate(class_names):
        rows = y_true == c
        if c == normal_index or not rows.any():
            continue
        per_type[name] = {"n": int(rows.sum()), "flagged": int(flag[rows].sum()), "flag_rate": float(flag[rows].mean())}
    return {
        "n_alerts": int(len(flag)),
        "n_false_alarms": int(false_alarm.sum()),
        "n_flagged": int(flag.sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "flag_rate_true_attacks": float(flag[attack].mean()) if attack.any() else None,
        "flag_rate_per_attack_type": per_type,
    }


def train_percentiles(sorted_train, X):
    """Share of real training rows with a value <= each value of X, per column. sorted_train: (n, f) sorted per column."""
    X = np.asarray(X, dtype=np.float64)
    n = sorted_train.shape[0]
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        out[:, j] = np.searchsorted(sorted_train[:, j], X[:, j], side="right") / n
    return out


def onehot_base(column, categorical_bases):
    """(base, category) when `column` is a one-hot column of a known categorical feature (case-insensitive),
    else None. Longest base first, so a feature that merely starts with a shorter base is not mapped."""
    low = column.lower()
    for base in sorted(categorical_bases, key=len, reverse=True):
        prefix = base.lower() + "_"
        if low.startswith(prefix) and len(column) > len(prefix):
            return base, column[len(prefix):]
    return None


def ordinal(n):
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def describe(name, descriptions):
    return descriptions.get(name, name)


def feature_phrase(column, value, percentile, binary_max, descriptions, categorical_bases):
    """Short wording of one feature value for an analyst.

    binary_max: the larger of the two training values for binary columns, else None.
    """
    oh = onehot_base(column, categorical_bases)
    if oh is not None:
        base, cat = oh
        present = binary_max is not None and value >= binary_max - 1e-9
        return f"{describe(base, descriptions)} is {'' if present else 'not '}{cat}"
    desc = describe(column, descriptions)
    if binary_max is not None:
        return f"{desc}: {'yes' if value >= binary_max - 1e-9 else 'no'}"
    if percentile >= HIGH_PCT:
        return f"high {desc}"
    if percentile <= LOW_PCT:
        return f"low {desc}"
    return f"{desc} ({ordinal(round(100 * percentile))} percentile)"


def summary_sentence(p_attack, stage1_features, predicted_type, type_proba, low_confidence):
    """One sentence: why flagged (top Stage 1 features pushing towards attack) and the attack type.

    stage1_features: list of (shap_value, phrase) sorted by |shap| descending.
    """
    pushing = [ph for v, ph in stage1_features if v > 0][:2]
    if len(pushing) < 2:
        pushing += [ph for v, ph in stage1_features if ph not in pushing][: 2 - len(pushing)]
    because = " and ".join(pushing) if pushing else "no single dominant feature"
    text = (f"Flagged (P(attack)={p_attack:.2f}) mainly because of {because}; "
            f"classified as {predicted_type} ({type_proba:.2f})")
    if low_confidence:
        text += "; low Stage 2 confidence: possible false alarm"
    return text + "."


def build_record(alert_id, row_index, row_position, stage1, stage2, flag, summary, true_label):
    return {
        "alert_id": alert_id,
        "row_index": row_index,
        "row_position": int(row_position),
        "stage1": stage1,
        "stage2": stage2,
        "confidence_flag": flag,
        "summary": summary,
        "evaluation_only": {"true_label": true_label},
    }


def real_attack_rows(X_train, y_train, normal_index):
    """Attack rows of the real training split (the LIME statistics for Stage 2); never resampled rows."""
    return X_train[np.asarray(y_train) != normal_index]


def time_stats(seconds):
    s = np.asarray(seconds, dtype=np.float64)
    if not len(s):
        return {"n": 0}
    return {"n": int(len(s)), "mean_s": float(s.mean()), "median_s": float(np.median(s)),
            "p95_s": float(np.quantile(s, 0.95)), "per_alert_from_batch": False}


def to_jsonable(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


# ---------------------------------------------------------------- run folder


def resolve_paths(run_dir, seed, out=None):
    seed_dir = os.path.join(find_config_dir(run_dir), f"seed{seed}")
    if not os.path.isdir(os.path.join(seed_dir, "stage1")):
        raise SystemExit(f"{seed_dir}/stage1 not found")
    s2 = glob.glob(os.path.join(seed_dir, "stage2", "runs", "tabnet_*", f"seed{seed}"))
    if len(s2) != 1:
        raise SystemExit(f"{seed_dir}: expected one stage2/runs/tabnet_*/seed{seed} folder, found {len(s2)}")
    return {
        "seed_dir": seed_dir,
        "stage1": os.path.join(seed_dir, "stage1"),
        "stage2": s2[0],
        "combined": os.path.join(seed_dir, "combined"),
        "out": out or os.path.join(seed_dir, "alerts"),
    }


def load_json(path):
    with open(path) as f:
        return json.load(f)


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=to_jsonable)


def load_run_arrays(paths):
    thr = load_json(os.path.join(paths["stage1"], "threshold.json"))["threshold"]
    lmap = load_json(os.path.join(paths["stage2"], "label_map.json"))
    if lmap.get("all_classes"):
        raise SystemExit("Stage 2 run was trained on all classes; a two-stage run is needed")
    arrays = {
        "threshold": float(thr),
        "original_ids": list(lmap["original_ids"]),
        "attack_names": list(lmap["names"]),
    }
    for split in ("val", "test"):
        arrays[f"p_{split}"] = np.load(os.path.join(paths["stage1"], f"p_attack_{split}.npy"))
        arrays[f"q_{split}"] = np.load(os.path.join(paths["stage2"], f"proba_{split}_all.npy"))
    return arrays


# ---------------------------------------------------------------- select


def cmd_select(args):
    paths = resolve_paths(args.run_dir, args.seed, args.out)
    os.makedirs(paths["out"], exist_ok=True)
    class_names, normal_index = load_dataset_meta(args.data_dir)
    run = load_run_arrays(paths)
    y_train = load_split_labels(args.data_dir, "Y_train.pkl")
    y_test = load_split_labels(args.data_dir, "Y_test.pkl")
    if len(run["p_test"]) != len(y_test) or len(run["q_test"]) != len(y_test):
        raise SystemExit("Saved test arrays do not match the test labels")
    attack_names = [class_names[i] for i in run["original_ids"]]
    if attack_names != run["attack_names"]:
        raise SystemExit("Stage 2 label map does not match this dataset's attack classes")

    alert_pos = select_alerts(run["p_test"], run["threshold"])
    stage2_type = np.asarray(run["original_ids"])[np.argmax(run["q_test"][alert_pos], axis=1)]
    rare = rare_attack_classes(y_train, class_names, normal_index)
    rare_ids = [class_names.index(c) for c in rare]
    cats = alert_categories(y_test[alert_pos], stage2_type, normal_index, rare_ids)
    sample = sample_alerts(cats, args.alert_sample, args.seed)
    if args.lime == "all":
        lime_rows = list(range(len(alert_pos)))
    elif args.lime == "sample":
        lime_rows = sorted(sample)
    else:
        lime_rows = []

    selection = {
        "threshold": run["threshold"],
        "n_test_rows": int(len(y_test)),
        "alert_positions": alert_pos.tolist(),
        "sample": {str(k): v for k, v in sample.items()},
        "lime_rows": lime_rows,
        "rare_classes": rare,
        "category_counts": {c: int((cats == c).sum()) for c in CATEGORIES},
        "settings": {"seed": args.seed, "alert_sample": args.alert_sample, "lime": args.lime,
                     "top_k": args.top_k, "lime_num_samples": args.lime_samples,
                     "lime_num_features": args.lime_features, "lime_max_rows": args.lime_max_rows},
    }
    save_json(selection, os.path.join(paths["out"], "selection.json"))
    print(f"[SELECT] {len(alert_pos)} alerts of {len(y_test)} test rows | sample {len(sample)} | LIME rows {len(lime_rows)}")
    print(f"[SELECT] categories: {selection['category_counts']} | rare classes: {rare}")


# ---------------------------------------------------------------- stage 1


def cmd_stage1(args):
    if "torch" in sys.modules:
        raise SystemExit("PyTorch is loaded in this process; Stage 1 (LightGBM) must run in its own process.")
    import joblib

    from Shap_Lime import lime_explainer, lime_weights, tree_shap_binary

    paths = resolve_paths(args.run_dir, args.seed, args.out)
    sel = load_json(os.path.join(paths["out"], "selection.json"))
    st = sel["settings"]
    run = load_run_arrays(paths)
    X_train, _, X_test, _, _, _ = load_artifacts(args.data_dir)
    pos = np.asarray(sel["alert_positions"], dtype=np.int64)
    X_alerts = X_test.iloc[pos]

    t = time.time()
    model = joblib.load(os.path.join(paths["stage1"], "model.joblib"))
    load_s = time.time() - t
    p = model.predict_proba(X_alerts)[:, 1] if len(pos) else np.empty(0)
    diff = float(np.abs(p - run["p_test"][pos]).max()) if len(pos) else 0.0
    if diff > PROBA_TOL_STAGE1:
        raise SystemExit(f"Reloaded Stage 1 model does not reproduce the saved probabilities (max diff {diff:.2e})")

    t = time.time()
    values, base, info = tree_shap_binary(model, X_alerts)
    shap_s = time.time() - t
    np.save(os.path.join(paths["out"], "stage1_shap.npy"), values.astype(np.float32))

    cols = X_train.columns.tolist()
    lime_out, lime_times = {}, []
    explainer_s, n_lime_rows = 0.0, 0
    if sel["lime_rows"]:
        t = time.time()
        explainer, n_lime_rows = lime_explainer(X_train, cols, ["normal", "attack"], seed=st["seed"],
                                                max_rows=st["lime_max_rows"])
        explainer_s = time.time() - t

        def predict_fn(Z):
            return model.predict_proba(pd.DataFrame(Z, columns=cols))

        for k in sel["lime_rows"]:
            t = time.time()
            lime_out[str(k)] = lime_weights(explainer, X_alerts.iloc[k].to_numpy(), predict_fn, label=1,
                                            num_features=st["lime_num_features"],
                                            num_samples=st["lime_num_samples"], seed=st["seed"])
            lime_times.append(time.time() - t)
    save_json(lime_out, os.path.join(paths["out"], "stage1_lime.json"))
    save_json({
        "shap": {**info, "base_value": base, "batch_s": shap_s, "n_alerts": int(len(pos)),
                 "per_alert_s": shap_s / len(pos) if len(pos) else None, "per_alert_from_batch": True},
        "lime": {**time_stats(lime_times), "explainer_build_s": explainer_s, "statistics_rows": n_lime_rows,
                 "statistics_source": "real training rows (Stage 1 training data)"},
        "lime_seconds": lime_times,
        "model_load_s": load_s,
        "proba_check_max_diff": diff,
    }, os.path.join(paths["out"], "stage1_timing.json"))
    print(f"[STAGE1] TreeSHAP {len(pos)} alerts in {shap_s:.2f}s (additivity {info['additivity_max_error']:.1e}) "
          f"| LIME {len(lime_times)} rows | proba check {diff:.1e}")


# ---------------------------------------------------------------- stage 2


def cmd_stage2(args):
    if "lightgbm" in sys.modules:
        raise SystemExit("LightGBM is loaded in this process; Stage 2 (PyTorch) must run in its own process.")
    from Shap_Lime import lime_explainer, lime_weights
    from tabnet_model import TabNetModel

    paths = resolve_paths(args.run_dir, args.seed, args.out)
    sel = load_json(os.path.join(paths["out"], "selection.json"))
    st = sel["settings"]
    run = load_run_arrays(paths)
    _, normal_index = load_dataset_meta(args.data_dir)
    X_train, _, X_test, y_train, _, _ = load_artifacts(args.data_dir)
    pos = np.asarray(sel["alert_positions"], dtype=np.int64)
    X_alerts = X_test.iloc[pos]

    t = time.time()
    model = TabNetModel.load(os.path.join(paths["stage2"], "model.zip"))
    load_s = time.time() - t
    q = model.predict_proba(X_alerts) if len(pos) else np.empty((0, len(run["attack_names"])))
    diff = float(np.abs(q - run["q_test"][pos]).max()) if len(pos) else 0.0
    if diff > PROBA_TOL_STAGE2:
        raise SystemExit(f"Reloaded Stage 2 model does not reproduce the saved probabilities (max diff {diff:.2e})")

    t = time.time()
    masks = model.explain_masks(X_alerts) if len(pos) else np.empty((0, X_test.shape[1]))
    mask_s = time.time() - t
    np.save(os.path.join(paths["out"], "stage2_masks.npy"), masks.astype(np.float32))

    lime_out, lime_times = {}, []
    explainer_s, n_lime_rows = 0.0, 0
    if sel["lime_rows"]:
        X_attack_real = real_attack_rows(X_train, y_train, normal_index)
        t = time.time()
        explainer, n_lime_rows = lime_explainer(X_attack_real, X_train.columns.tolist(), run["attack_names"],
                                                seed=st["seed"], max_rows=st["lime_max_rows"])
        explainer_s = time.time() - t
        pred = np.argmax(run["q_test"][pos], axis=1)
        for k in sel["lime_rows"]:
            t = time.time()
            lime_out[str(k)] = lime_weights(explainer, X_alerts.iloc[k].to_numpy(), model.predict_proba,
                                            label=int(pred[k]), num_features=st["lime_num_features"],
                                            num_samples=st["lime_num_samples"], seed=st["seed"])
            lime_times.append(time.time() - t)
    save_json(lime_out, os.path.join(paths["out"], "stage2_lime.json"))
    save_json({
        "masks": {"batch_s": mask_s, "n_alerts": int(len(pos)),
                  "per_alert_s": mask_s / len(pos) if len(pos) else None, "per_alert_from_batch": True},
        "lime": {**time_stats(lime_times), "explainer_build_s": explainer_s, "statistics_rows": n_lime_rows,
                 "statistics_source": "real attack rows of the training split (not resampled)"},
        "lime_seconds": lime_times,
        "model_load_s": load_s,
        "proba_check_max_diff": diff,
    }, os.path.join(paths["out"], "stage2_timing.json"))
    print(f"[STAGE2] masks {len(pos)} alerts in {mask_s:.2f}s | LIME {len(lime_times)} rows | proba check {diff:.1e}")


# ---------------------------------------------------------------- bundle


def load_descriptions(data_dir):
    with open(os.path.join(data_dir, "meta.json")) as f:
        dataset = json.load(f).get("dataset")
    with open(DESCRIPTIONS_PATH) as f:
        table = json.load(f)
    entry = table.get(dataset, {"categorical": [], "features": {}})
    return entry["features"], entry["categorical"]


def binary_maxima(X_train):
    """Larger training value of every column that has exactly two distinct training values, else None."""
    out = []
    for c in X_train.columns:
        u = pd.unique(X_train[c])
        out.append(float(np.max(u)) if len(u) == 2 else None)
    return out


def top_items(weights, k):
    return sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)[:k]


def cmd_bundle(args):
    paths = resolve_paths(args.run_dir, args.seed, args.out)
    out = paths["out"]
    sel = load_json(os.path.join(out, "selection.json"))
    k_top = sel["settings"]["top_k"]
    class_names, normal_index = load_dataset_meta(args.data_dir)
    run = load_run_arrays(paths)
    X_train, _, X_test, y_train, y_val, y_test = load_artifacts(args.data_dir)
    if not X_test.index.is_unique:
        raise SystemExit("X_test index labels are not unique")
    descriptions, cat_bases = load_descriptions(args.data_dir)
    cols = X_train.columns.tolist()
    original_ids = np.asarray(run["original_ids"])
    attack_names = run["attack_names"]

    pos = np.asarray(sel["alert_positions"], dtype=np.int64)
    if not np.array_equal(pos, select_alerts(run["p_test"], run["threshold"])):
        raise SystemExit("selection.json does not match the saved Stage 1 probabilities")
    shap_vals = np.load(os.path.join(out, "stage1_shap.npy"))
    masks = np.load(os.path.join(out, "stage2_masks.npy"))
    if shap_vals.shape != (len(pos), len(cols)) or masks.shape != (len(pos), len(cols)):
        raise SystemExit("Explanation arrays do not match the number of alerts")
    lime1, lime2 = load_json(os.path.join(out, "stage1_lime.json")), load_json(os.path.join(out, "stage2_lime.json"))
    t1, t2 = load_json(os.path.join(out, "stage1_timing.json")), load_json(os.path.join(out, "stage2_timing.json"))

    # low_stage2_confidence: cut-off from validation alerts only
    val_alerts = select_alerts(run["p_val"], run["threshold"])
    q_val = run["q_val"][val_alerts]
    val_type = original_ids[np.argmax(q_val, axis=1)]
    yv = y_val[val_alerts]
    correct_val = (yv != normal_index) & (val_type == yv)
    cutoff = flag_cutoff(q_val.max(axis=1)[correct_val])
    val_flag = apply_flag(q_val.max(axis=1), cutoff)

    q = run["q_test"][pos]
    top_p = q.max(axis=1)
    pred_idx = np.argmax(q, axis=1)
    pred_type = original_ids[pred_idx]
    flag = apply_flag(top_p, cutoff)
    yt = y_test[pos]
    flag_eval = {
        "rule": f"flag when Stage 2 top probability < the {FLAG_QUANTILE:.0%} quantile of the top probability on "
                f"validation alerts that are true attacks typed correctly (no flag if fewer than {FLAG_MIN_ROWS})",
        "cutoff": cutoff,
        "n_val_correct_attack_alerts": int(correct_val.sum()),
        "test": evaluate_flag(flag, yt, normal_index, class_names),
        "val": evaluate_flag(val_flag, yv, normal_index, class_names),
    }
    save_json(flag_eval, os.path.join(out, "flag_eval.json"))

    # false alarms, checked against the run's error breakdown
    fa = yt == normal_index
    fa_types = {class_names[t]: int((pred_type[fa] == t).sum()) for t in np.unique(pred_type[fa])}
    bd = load_json(os.path.join(paths["combined"], "error_breakdown.json"))["test"]
    if bd["totals"]["alerts"] != len(pos) or bd["totals"]["false_alerts"] != int(fa.sum()):
        raise SystemExit(
            f"Alert counts differ from error_breakdown.json: alerts {len(pos)} vs {bd['totals']['alerts']}, "
            f"false alarms {int(fa.sum())} vs {bd['totals']['false_alerts']}"
        )
    if bd["normal"]["false_alarm_types"] != fa_types:
        raise SystemExit("False-alarm types differ from error_breakdown.json")
    save_json({"n_alerts": int(len(pos)), "n_false_alarms": int(fa.sum()),
               "false_alarm_share_of_alerts": float(fa.mean()) if len(pos) else None,
               "stage2_type_of_false_alarms": fa_types,
               "flagged_low_confidence": int((flag & fa).sum())}, os.path.join(out, "false_alarms.json"))

    # feature wording
    Xa = X_test.iloc[pos].to_numpy(dtype=np.float64)
    sorted_train = np.sort(X_train.to_numpy(dtype=np.float64), axis=0)
    pct = train_percentiles(sorted_train, Xa)
    bmax = binary_maxima(X_train)

    def feat(i, j, key, value):
        return {"feature": cols[j], key: float(value),
                "value_percentile": None if bmax[j] is not None else float(pct[i, j]),
                "wording": feature_phrase(cols[j], Xa[i, j], pct[i, j], bmax[j], descriptions, cat_bases)}

    col_idx = {c: j for j, c in enumerate(cols)}
    records = []
    with open(os.path.join(out, "alerts.jsonl"), "w") as f:
        for i, p in enumerate(pos):
            order1 = np.argsort(-np.abs(shap_vals[i]))[:k_top]
            order2 = np.argsort(-masks[i])[:k_top]
            s1_feats = [feat(i, j, "shap", shap_vals[i, j]) for j in order1]
            l1, l2 = lime1.get(str(i)), lime2.get(str(i))
            stage1 = {
                "p_attack": float(run["p_test"][p]),
                "threshold": run["threshold"],
                "shap_output": "log_odds",
                "shap_base_value": t1["shap"]["base_value"],
                "top_features": s1_feats,
                "lime": None if l1 is None else [
                    {**feat(i, col_idx[n], "weight", w)} for n, w in top_items(l1, k_top)],
            }
            stage2 = {
                "predicted_type": class_names[pred_type[i]],
                "probabilities": {n: float(v) for n, v in zip(attack_names, q[i])},
                "top_features": [feat(i, j, "mask_importance", masks[i, j]) for j in order2],
                "lime": None if l2 is None else [
                    {**feat(i, col_idx[n], "weight", w)} for n, w in top_items(l2, k_top)],
            }
            flag_rec = {"low_stage2_confidence": bool(flag[i]), "top_probability": float(top_p[i]), "cutoff": cutoff}
            summary = summary_sentence(stage1["p_attack"], [(d["shap"], d["wording"]) for d in s1_feats],
                                       stage2["predicted_type"], float(top_p[i]), bool(flag[i]))
            rec = build_record(f"S{args.seed}-{i:06d}", to_jsonable(X_test.index[p]), p, stage1, stage2, flag_rec,
                               summary, class_names[yt[i]])
            f.write(json.dumps(rec, default=to_jsonable) + "\n")
            records.append(rec)

    # timing
    lime1_stats, lime2_stats = time_stats(t1["lime_seconds"]), time_stats(t2["lime_seconds"])
    per_alert = {
        "stage1_treeshap_s": t1["shap"]["per_alert_s"],
        "stage2_masks_s": t2["masks"]["per_alert_s"],
        "stage1_lime_mean_s": lime1_stats.get("mean_s"),
        "stage2_lime_mean_s": lime2_stats.get("mean_s"),
    }
    fast = [v for v in (per_alert["stage1_treeshap_s"], per_alert["stage2_masks_s"]) if v is not None]
    timing = {
        "stage1": {"treeshap": t1["shap"], "lime": {**lime1_stats, **{k: v for k, v in t1["lime"].items() if k not in lime1_stats}},
                   "model_load_s": t1["model_load_s"]},
        "stage2": {"masks": t2["masks"], "lime": {**lime2_stats, **{k: v for k, v in t2["lime"].items() if k not in lime2_stats}},
                   "model_load_s": t2["model_load_s"]},
        "per_alert": {**per_alert,
                      "shap_plus_masks_s": sum(fast) if fast else None,
                      "all_methods_s": sum(v for v in per_alert.values() if v is not None)},
        "machine": {"platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count()},
    }
    save_json(timing, os.path.join(out, "timing.json"))

    sample = {int(k): v for k, v in sel["sample"].items()}
    write_report(os.path.join(out, "report.html"), records, sample, sel, flag_eval, load_json(os.path.join(out, "false_alarms.json")),
                 timing, args.data_dir, paths["seed_dir"])
    print(f"[BUNDLE] {len(records)} alert records | false alarms {int(fa.sum())} | flag cut-off "
          f"{'none' if cutoff is None else f'{cutoff:.4f}'} | flagged {int(flag.sum())} "
          f"(precision {flag_eval['test']['precision']}, recall {flag_eval['test']['recall']})")


# ---------------------------------------------------------------- HTML report


def _chart(rec):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("Stage 1 TreeSHAP (log-odds)", rec["stage1"]["top_features"], "shap"),
        ("Stage 1 LIME (P(attack))", rec["stage1"]["lime"], "weight"),
        ("Stage 2 TabNet mask (share)", rec["stage2"]["top_features"], "mask_importance"),
        (f"Stage 2 LIME (P({rec['stage2']['predicted_type']}))", rec["stage2"]["lime"], "weight"),
    ]
    panels = [p for p in panels if p[1]]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 2.6))
    axes = np.atleast_1d(axes)
    for ax, (title, items, key) in zip(axes, panels):
        names = [d["feature"][:28] for d in items][::-1]
        vals = [d[key] for d in items][::-1]
        ax.barh(names, vals, color=["#c0392b" if v > 0 else "#2471a3" for v in vals])
        ax.axvline(0, color="#555", lw=0.6)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def write_report(path, records, sample, sel, flag_eval, false_alarms, timing, data_dir, seed_dir):
    e = html.escape
    fmt = lambda v: "–" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v)  # noqa: E731
    fe = flag_eval["test"]
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Alert explanations</title><style>"
        "body{font-family:sans-serif;margin:24px;max-width:1300px;color:#222}"
        ".card{border:1px solid #ccc;border-radius:6px;padding:12px;margin:14px 0}"
        ".tag{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;background:#eee;margin-right:6px}"
        ".flag{background:#f5b7b1}.eval{color:#777;font-size:12px}"
        "table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ddd;padding:3px 8px}"
        "</style></head><body>",
        "<h1>Alert explanations</h1>",
        f"<p>Run: <code>{e(seed_dir)}</code><br>Data: <code>{e(data_dir)}</code></p>",
        "<table><tr><th>Test rows</th><th>Alerts</th><th>False alarms</th><th>Flag cut-off</th>"
        "<th>Flagged</th><th>Flag precision</th><th>Flag recall</th><th>Flag rate on true attacks</th></tr>",
        f"<tr><td>{sel['n_test_rows']}</td><td>{len(records)}</td><td>{false_alarms['n_false_alarms']}</td>"
        f"<td>{fmt(flag_eval['cutoff'])}</td><td>{fe['n_flagged']}</td><td>{fmt(fe['precision'])}</td>"
        f"<td>{fmt(fe['recall'])}</td><td>{fmt(fe['flag_rate_true_attacks'])}</td></tr></table>",
        f"<p>Stage 2 type given to false alarms: {e(json.dumps(false_alarms['stage2_type_of_false_alarms']))}</p>",
        f"<p>Time per alert: TreeSHAP {fmt(timing['per_alert']['stage1_treeshap_s'])} s, "
        f"masks {fmt(timing['per_alert']['stage2_masks_s'])} s (batch time / alerts), "
        f"LIME Stage 1 {fmt(timing['per_alert']['stage1_lime_mean_s'])} s, "
        f"LIME Stage 2 {fmt(timing['per_alert']['stage2_lime_mean_s'])} s (mean per alert).</p>",
        "<p class='eval'>Feature values are shown as percentiles of the real training rows (scaled features; the "
        "original units were not kept). TreeSHAP is in log-odds, LIME in probability, masks as a share of "
        "attention: compare rankings, not magnitudes. The true label is for evaluation only; an analyst would "
        "not see it.</p>",
        f"<h2>Sample of {len(sample)} alerts</h2>",
    ]
    for i, cat in sample.items():
        r = records[i]
        s1, s2, fl = r["stage1"], r["stage2"], r["confidence_flag"]
        probs = ", ".join(f"{e(n)} {v:.3f}" for n, v in sorted(s2["probabilities"].items(), key=lambda kv: -kv[1]))
        parts.append(
            f"<div class='card'><span class='tag'>{e(cat.replace('_', ' '))}</span>"
            f"<span class='tag'>{e(r['alert_id'])}</span><span class='tag'>test row {e(str(r['row_index']))}</span>"
            + ("<span class='tag flag'>low Stage 2 confidence</span>" if fl["low_stage2_confidence"] else "")
            + f"<p><b>{e(r['summary'])}</b></p>"
            f"<p>P(attack) {s1['p_attack']:.4f} (threshold {s1['threshold']:.4g}) · Stage 2: {probs}</p>"
            f"<p>Stage 1 features: {e('; '.join(d['wording'] for d in s1['top_features']))}<br>"
            f"Stage 2 features: {e('; '.join(d['wording'] for d in s2['top_features']))}</p>"
            f"<img alt='explanations' src='data:image/png;base64,{_chart(r)}'>"
            f"<p class='eval'>True label (evaluation only): {e(r['evaluation_only']['true_label'])}</p></div>"
        )
    parts.append("</body></html>")
    with open(path, "w") as f:
        f.write("\n".join(parts))


# ---------------------------------------------------------------- orchestrator


def code_sha():
    root = os.path.dirname(BASE_DIR)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=root,
                           capture_output=True, text=True).stdout.strip()
    return sha + ("\n(dirty)" if dirty else "")


def cmd_run(args):
    paths = resolve_paths(args.run_dir, args.seed, args.out)
    out = paths["out"]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "CODE_SHA"), "w") as f:
        f.write(code_sha() + "\n")
    common = ["--run-dir", args.run_dir, "--data-dir", args.data_dir, "--seed", str(args.seed), "--out", out]
    py, here = sys.executable, os.path.abspath(__file__)
    select_opts = ["--alert-sample", str(args.alert_sample), "--lime", args.lime, "--top-k", str(args.top_k),
                   "--lime-samples", str(args.lime_samples), "--lime-features", str(args.lime_features),
                   "--lime-max-rows", str(args.lime_max_rows)]
    steps = [(name, [py, here, name, *common, *(select_opts if name == "select" else [])],
              os.path.join(out, f"{name}.log")) for name in ("select", "stage1", "stage2", "bundle")]
    t = time.time()
    failed = run_steps(steps)
    if failed:
        name, code, tail = failed
        raise SystemExit(f"Step '{name}' failed with exit code {code}. Last log lines:\n{tail}")
    for name, _, log in steps:
        with open(log) as f:
            print("".join(line for line in f if line.startswith("[")), end="")
    print(f"Alert explanations written to {out} in {time.time() - t:.0f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name, fn in (("run", cmd_run), ("select", cmd_select), ("stage1", cmd_stage1),
                     ("stage2", cmd_stage2), ("bundle", cmd_bundle)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--run-dir", required=True, help="two_stage.py run output folder (or its configuration folder)")
        p.add_argument("--data-dir", required=True)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--out", default=None, help="output folder (default: <seed dir>/alerts)")
        if name in ("run", "select"):
            p.add_argument("--alert-sample", type=int, default=200, help="alerts in the HTML report")
            p.add_argument("--lime", choices=["sample", "all", "none"], default="sample",
                           help="alerts explained with LIME (default: the report sample)")
            p.add_argument("--top-k", type=int, default=5)
            p.add_argument("--lime-samples", type=int, default=2000, help="LIME perturbation samples per alert")
            p.add_argument("--lime-features", type=int, default=10)
            p.add_argument("--lime-max-rows", type=int, default=5000, help="real training rows for LIME statistics")
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
