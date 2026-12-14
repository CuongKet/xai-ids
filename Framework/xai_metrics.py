"""
Quality of the per-alert explanations of the two-stage IDS: faithfulness, agreement, stability, time per
alert and global top features per attack type.

Works on finished two-stage runs that already have their alert explanations (`alert_explainer.py`,
`<seed dir>/alerts/`); no model is retrained. Methods: Stage 1 TreeSHAP (log-odds) and LIME (P(attack));
Stage 2 TabNet masks, LIME and KernelSHAP (probability of the predicted attack type).

    sample          seeded evaluation sample of real test alerts per true class (no model)
    stage1          Stage 1 metrics (LightGBM only)
    stage2          Stage 2 metrics (PyTorch only)
    aggregate-seed  per-seed tables (no model)
    summary         mean +- std over seeds, stability across model seeds, tables.md (no model)
    run             all of the above, each step in its own process

Metrics on the sample:
- faithfulness: the top-k features of each method (k = 1, 3, 5) are set to the median of the stage's real
  training rows and the drop of the explained output is compared with 10 random k-subsets;
- agreement: top-5 Jaccard and Spearman correlation of |attribution| between methods;
- stability: noisy copies of each alert (1 % of each feature's training std; binary and constant columns
  unchanged), LIME with several sampler seeds, and the same test rows explained by models trained with
  different seeds.

Only real rows are used: reference values, noise scale, LIME statistics and the KernelSHAP background come
from the real training rows of the stage (Stage 2: real attack rows); explained rows are real test alerts.

Example:
    .venv/bin/python Framework/xai_metrics.py run --run-dir Framework/data/nsl_none/outputs/p5_example \
        --data-dir Framework/data/nsl_none
"""

import argparse
import glob
import itertools
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from alert_explainer import (  # noqa: E402
    PROBA_TOL_STAGE1,
    PROBA_TOL_STAGE2,
    code_sha,
    load_json,
    load_run_arrays,
    real_attack_rows,
    resolve_paths,
    save_json,
)
from All_models import load_artifacts, load_dataset_meta, load_split_labels  # noqa: E402
from threshold_sweep import find_config_dir  # noqa: E402
from two_stage import run_steps  # noqa: E402

KS = (1, 3, 5)
TOP_AGREE = 5
N_RANDOM = 10
N_COPIES = 5
N_LIME_SEEDS = 5
NOISE_SHARE = 0.01
GLOBAL_TOP = 10
RARE_TEST_ROWS = 20
FALSE_ALARM = "false_alarm"
STAGE_METHODS = {
    "stage1": {"treeshap": True, "lime": True},  # method -> signed attribution
    "stage2": {"masks": False, "lime": True, "kernelshap": True},
}


# ---------------------------------------------------------------- pure helpers


def row_seed(base, position, copy=0, rep=0):
    """Seed for one (alert, copy, repeat): independent of which other alerts are processed."""
    return (base * 1_000_003 + position * 101 + copy * 7 + rep * 100_003) % (2 ** 31)


def sample_per_group(groups, per_class, stability_per_class, seed):
    """Seeded sample of alert indices per group, with a nested stability sub-sample.

    Returns {group: {"available": n, "sample": [...], "stability": [...]}}, groups in sorted order.
    """
    groups = np.asarray(groups, dtype=object)
    rng = np.random.default_rng(seed)
    out = {}
    for g in sorted(set(groups.tolist())):
        idx = np.flatnonzero(groups == g)
        chosen = rng.permutation(idx)[:per_class]
        out[g] = {"available": int(len(idx)), "sample": sorted(int(i) for i in chosen),
                  "stability": sorted(int(i) for i in chosen[:stability_per_class])}
    return out


def topk(v, k):
    """Indices of the k largest values (ties broken by column order)."""
    return np.argsort(-np.asarray(v, dtype=np.float64), kind="stable")[:k]


def jaccard(a, b):
    a, b = set(np.asarray(a).tolist()), set(np.asarray(b).tolist())
    return len(a & b) / len(a | b) if a | b else 1.0


def spearman_abs(a, b):
    """Spearman correlation of |a| and |b|; NaN when either is constant."""
    from scipy.stats import spearmanr

    a, b = np.abs(np.asarray(a, dtype=np.float64)), np.abs(np.asarray(b, dtype=np.float64))
    if np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(spearmanr(a, b).correlation)


def deletion_ranking(attr, signed):
    """Feature order for the deletion test: largest contribution towards the explained output first.

    Signed methods (SHAP, LIME) rank by signed value, so features pushing against the output come last;
    non-negative importances (masks) rank by value, which is the same ordering.
    """
    return np.argsort(-np.asarray(attr, dtype=np.float64), kind="stable")


def random_subsets(n_features, k, n_random, seed):
    rng = np.random.default_rng(seed)
    return [rng.choice(n_features, size=k, replace=False) for _ in range(n_random)]


def delete(row, features, reference):
    out = np.array(row, dtype=np.float64, copy=True)
    out[features] = reference[features]
    return out


def fixed_columns(X_train):
    """Columns left unchanged by the perturbation: at most two distinct training values (binary, one-hot, constant)."""
    X = np.asarray(X_train)
    return np.array([len(np.unique(X[:, j])) <= 2 for j in range(X.shape[1])])


def perturb(row, std, fixed, seed, share=NOISE_SHARE):
    """A noisy copy of one row: Gaussian noise with share x training std on non-fixed columns."""
    noise = np.random.default_rng(seed).normal(size=len(row)) * share * np.asarray(std, dtype=np.float64)
    noise[np.asarray(fixed)] = 0.0
    return np.asarray(row, dtype=np.float64) + noise


def common_alert_rows(position_lists):
    """Test row positions that are alerts in every seed."""
    sets = [set(map(int, p)) for p in position_lists]
    return sorted(set.intersection(*sets)) if sets else []


def mean_std(values):
    v = np.asarray([x for x in values if not (isinstance(x, float) and np.isnan(x))], dtype=np.float64)
    if not len(v):
        return float("nan"), float("nan"), 0
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, int(len(v))


# ---------------------------------------------------------------- sample


def seed_dirs(run_dir, seeds=None):
    config = find_config_dir(run_dir)
    found = {}
    for d in glob.glob(os.path.join(config, "seed*")):
        m = re.fullmatch(r"seed(\d+)", os.path.basename(d))
        if m and os.path.exists(os.path.join(d, "alerts", "selection.json")):
            found[int(m.group(1))] = d
    if seeds:
        missing = [s for s in seeds if s not in found]
        if missing:
            raise SystemExit(f"No finished alert explanations for seeds {missing} in {config}")
        found = {s: found[s] for s in seeds}
    if not found:
        raise SystemExit(f"No seed folder with alerts/selection.json in {config}")
    return config, dict(sorted(found.items()))


def xai_paths(run_dir, seed):
    paths = resolve_paths(run_dir, seed)  # "out" = <seed dir>/alerts (the alert explanations)
    paths["alerts"] = paths.pop("out")
    paths["xai"] = os.path.join(paths["seed_dir"], "xai")
    return paths


def alert_groups(y_alerts, class_names, normal_index):
    return np.array([FALSE_ALARM if y == normal_index else class_names[y] for y in y_alerts], dtype=object)


def cmd_sample(args):
    paths = xai_paths(args.run_dir, args.seed)
    os.makedirs(paths["xai"], exist_ok=True)
    class_names, normal_index = load_dataset_meta(args.data_dir)
    sel = load_json(os.path.join(paths["alerts"], "selection.json"))
    y_test = load_split_labels(args.data_dir, "Y_test.pkl")
    pos = np.asarray(sel["alert_positions"], dtype=np.int64)
    groups = alert_groups(y_test[pos], class_names, normal_index)
    per_group = sample_per_group(groups, args.per_class, args.stability_per_class, args.seed)
    alert_idx = sorted(i for g in per_group.values() for i in g["sample"])
    stab_idx = sorted(i for g in per_group.values() for i in g["stability"])
    test_counts = {FALSE_ALARM if c == normal_index else class_names[c]: int((y_test == c).sum())
                   for c in range(len(class_names))}
    sample = {
        "seed": args.seed,
        "alert_index": alert_idx,  # positions in the P5 alert list
        "row_position": [int(pos[i]) for i in alert_idx],  # positions in the test split
        "group": [str(groups[i]) for i in alert_idx],
        "stability": [i in set(stab_idx) for i in alert_idx],
        "groups": {g: {"available": v["available"], "sampled": len(v["sample"]), "stability": len(v["stability"]),
                       "test_rows": test_counts.get(g)} for g, v in per_group.items()},
        "settings": {"per_class": args.per_class, "stability_per_class": args.stability_per_class, "ks": list(KS),
                     "top_agree": TOP_AGREE, "n_random": N_RANDOM, "n_copies": N_COPIES,
                     "n_lime_seeds": N_LIME_SEEDS, "noise_share": NOISE_SHARE,
                     "lime_num_samples": args.lime_samples, "lime_max_rows": args.lime_max_rows,
                     "kernel_k": args.kernel_k, "kernel_max_rows": args.kernel_max_rows,
                     "kernel_nsamples": args.kernel_nsamples},
    }
    save_json(sample, os.path.join(paths["xai"], "sample.json"))
    print(f"[SAMPLE] {len(alert_idx)} alerts ({sum(sample['stability'])} for stability) | "
          + ", ".join(f"{g} {v['sampled']}/{v['available']}" for g, v in sample["groups"].items()))


# ---------------------------------------------------------------- stage metrics (shared)


def evaluate_stage(stage, X_rows, explain_fn, predict_fn, decision_fn, attrs, signed, sample, reference, std, fixed,
                   base_seed, slow):
    """Alert-level records of faithfulness, agreement and stability for one stage.

    X_rows: (n, f) sampled alerts. explain_fn(method, rows, alert_ids, seeds) -> (n, f) attributions for the
    explained output of the original alerts. predict_fn(rows, alert_ids) -> explained output (n,).
    decision_fn(rows, alert_ids) -> bool array: decision equals the original alert's decision.
    attrs: {method: (n, f)} attributions of the original alerts. slow: methods run on the stability subset only.
    """
    n, f = X_rows.shape
    groups, positions, stab = sample["group"], sample["row_position"], np.asarray(sample["stability"])
    methods = list(attrs)
    records = []

    # faithfulness: one batched prediction for all deletions
    rows, keys = [], []
    for i in range(n):
        for k in KS:
            for m in methods:
                rows.append(delete(X_rows[i], deletion_ranking(attrs[m][i], signed[m])[:k], reference))
                keys.append((i, k, m))
            for r, feats in enumerate(random_subsets(f, k, N_RANDOM, row_seed(base_seed, positions[i], rep=k))):
                rows.append(delete(X_rows[i], feats, reference))
                keys.append((i, k, f"random{r}"))
    before = predict_fn(X_rows, np.arange(n))
    after = predict_fn(np.vstack(rows), np.array([key[0] for key in keys]))
    drops = {key: float(before[key[0]] - a) for key, a in zip(keys, after)}
    for i in range(n):
        for k in KS:
            rand = float(np.mean([drops[(i, k, f"random{r}")] for r in range(N_RANDOM)]))
            for m in methods:
                d = drops[(i, k, m)]
                records.append({"stage": stage, "metric": "faithfulness", "method": m, "k": k, "group": groups[i],
                                 "row_position": positions[i], "value": d, "random_drop": rand,
                                 "better_than_random": float(d > rand)})

    # agreement
    for i in range(n):
        for a, b in itertools.combinations(methods, 2):
            records.append({"stage": stage, "metric": "agreement_jaccard", "method": f"{a}|{b}", "group": groups[i],
                            "row_position": positions[i],
                            "value": jaccard(topk(np.abs(attrs[a][i]), TOP_AGREE), topk(np.abs(attrs[b][i]), TOP_AGREE))})
            records.append({"stage": stage, "metric": "agreement_spearman", "method": f"{a}|{b}", "group": groups[i],
                            "row_position": positions[i], "value": spearman_abs(attrs[a][i], attrs[b][i])})

    # stability (a): noisy copies; slow methods on the stability subset only
    for m in methods:
        ids = np.flatnonzero(stab) if m in slow else np.arange(n)
        if not len(ids):
            continue
        copies = np.vstack([perturb(X_rows[i], std, fixed, row_seed(base_seed, positions[i], copy=c + 1))
                            for i in ids for c in range(N_COPIES)])
        owner = np.repeat(ids, N_COPIES)
        seeds = [row_seed(base_seed, positions[i], copy=c + 1) for i in ids for c in range(N_COPIES)]
        new_attr = explain_fn(m, copies, owner, seeds)
        same = decision_fn(copies, owner)
        for j, i in enumerate(owner):
            records.append({"stage": stage, "metric": "stability_perturbation", "method": m, "group": groups[i],
                            "row_position": positions[i],
                            "value": jaccard(topk(np.abs(attrs[m][i]), TOP_AGREE), topk(np.abs(new_attr[j]), TOP_AGREE)),
                            "decision_unchanged": float(same[j])})

    # stability (b): LIME sampler seeds on the stability subset
    if "lime" in methods:
        ids = np.flatnonzero(stab)
        reps = [explain_fn("lime", X_rows[ids], ids, [row_seed(base_seed, positions[i], rep=r + 1) for i in ids])
                for r in range(N_LIME_SEEDS)]
        for j, i in enumerate(ids):
            for r1, r2 in itertools.combinations(range(N_LIME_SEEDS), 2):
                records.append({"stage": stage, "metric": "stability_lime_seed", "method": "lime", "group": groups[i],
                                "row_position": positions[i],
                                "value": jaccard(topk(np.abs(reps[r1][j]), TOP_AGREE), topk(np.abs(reps[r2][j]), TOP_AGREE))})
    return records


def write_stage_outputs(paths, stage, records, attrs, timings):
    pd.DataFrame(records).to_csv(os.path.join(paths["xai"], f"{stage}_records.csv"), index=False)
    np.savez_compressed(os.path.join(paths["xai"], f"{stage}_attributions.npz"), **attrs)
    save_json(timings, os.path.join(paths["xai"], f"{stage}_timing.json"))


def lime_matrix(explainer, rows, labels, predict_fn, n_features, num_samples, seeds):
    """LIME weights over all features for each row, as an (n, f) array, plus seconds per row."""
    from Shap_Lime import lime_weights

    names = explainer.feature_names
    out, secs = np.zeros((len(rows), n_features)), []
    for i, row in enumerate(rows):
        t = time.time()
        w = lime_weights(explainer, row, predict_fn, label=int(labels[i]), num_features=n_features,
                         num_samples=num_samples, seed=int(seeds[i]))
        out[i] = [w.get(c, 0.0) for c in names]
        secs.append(time.time() - t)
    return out, secs


# ---------------------------------------------------------------- stage 1


def cmd_stage1(args):
    if "torch" in sys.modules:
        raise SystemExit("PyTorch is loaded in this process; Stage 1 (LightGBM) must run in its own process.")
    import joblib

    from Shap_Lime import lime_explainer, tree_shap_binary

    paths = xai_paths(args.run_dir, args.seed)
    sample = load_json(os.path.join(paths["xai"], "sample.json"))
    st = sample["settings"]
    run = load_run_arrays(paths)
    X_train, _, X_test, _, _, _ = load_artifacts(args.data_dir)
    cols = X_train.columns.tolist()
    pos = np.asarray(sample["row_position"], dtype=np.int64)
    X_rows = X_test.iloc[pos].to_numpy(dtype=np.float64)
    model = joblib.load(os.path.join(paths["stage1"], "model.joblib"))

    def proba(Z):
        return model.predict_proba(pd.DataFrame(np.asarray(Z, dtype=np.float64), columns=cols))

    diff = float(np.abs(proba(X_rows)[:, 1] - run["p_test"][pos]).max()) if len(pos) else 0.0
    if diff > PROBA_TOL_STAGE1:
        raise SystemExit(f"Reloaded Stage 1 model does not reproduce the saved probabilities (max diff {diff:.2e})")

    shap_all = np.load(os.path.join(paths["alerts"], "stage1_shap.npy"))
    attrs = {"treeshap": shap_all[np.asarray(sample["alert_index"])].astype(np.float64)}
    explainer, n_rows = lime_explainer(X_train, cols, ["normal", "attack"], seed=args.seed, max_rows=st["lime_max_rows"])
    ones = np.ones(len(pos), dtype=int)
    attrs["lime"], lime_secs = lime_matrix(explainer, X_rows, ones, proba, len(cols), st["lime_num_samples"],
                                           [row_seed(args.seed, p) for p in pos])

    def explain_fn(method, rows, owner, seeds):
        if method == "treeshap":
            return tree_shap_binary(model, pd.DataFrame(rows, columns=cols))[0]
        return lime_matrix(explainer, rows, np.ones(len(rows), dtype=int), proba, len(cols),
                           st["lime_num_samples"], seeds)[0]

    thr = run["threshold"]
    reference = np.median(X_train.to_numpy(dtype=np.float64), axis=0)
    records = evaluate_stage(
        "stage1", X_rows, explain_fn,
        predict_fn=lambda Z, owner: proba(Z)[:, 1],
        decision_fn=lambda Z, owner: proba(Z)[:, 1] >= thr,
        attrs=attrs, signed=STAGE_METHODS["stage1"], sample=sample,
        reference=reference,
        std=X_train.to_numpy(dtype=np.float64).std(axis=0),
        fixed=fixed_columns(X_train.to_numpy()), base_seed=args.seed, slow={"lime"},
    )
    p5 = load_json(os.path.join(paths["alerts"], "stage1_timing.json"))
    timings = {"treeshap": {"per_alert_s": p5["shap"]["per_alert_s"], "per_alert_from_batch": True},
               "lime": {"seconds": lime_secs, "statistics_rows": n_rows}, "proba_check_max_diff": diff,
               "reference_prediction": {"p_attack": float(proba(reference[None, :])[0, 1]), "threshold": float(thr)}}
    write_stage_outputs(paths, "stage1", records, attrs, timings)
    print(f"[STAGE1] {len(pos)} alerts | {len(records)} records | LIME mean {np.mean(lime_secs):.3f}s | proba check {diff:.1e}")


# ---------------------------------------------------------------- stage 2


def cmd_stage2(args):
    if "lightgbm" in sys.modules:
        raise SystemExit("LightGBM is loaded in this process; Stage 2 (PyTorch) must run in its own process.")
    from Shap_Lime import kernel_shap_column, kmeans_background, lime_explainer
    from tabnet_model import TabNetModel

    paths = xai_paths(args.run_dir, args.seed)
    sample = load_json(os.path.join(paths["xai"], "sample.json"))
    st = sample["settings"]
    run = load_run_arrays(paths)
    _, normal_index = load_dataset_meta(args.data_dir)
    X_train, _, X_test, y_train, _, _ = load_artifacts(args.data_dir)
    cols = X_train.columns.tolist()
    pos = np.asarray(sample["row_position"], dtype=np.int64)
    X_rows = X_test.iloc[pos].to_numpy(dtype=np.float64)
    model = TabNetModel.load(os.path.join(paths["stage2"], "model.zip"))

    q = model.predict_proba(X_rows)
    diff = float(np.abs(q - run["q_test"][pos]).max()) if len(pos) else 0.0
    if diff > PROBA_TOL_STAGE2:
        raise SystemExit(f"Reloaded Stage 2 model does not reproduce the saved probabilities (max diff {diff:.2e})")
    target = np.argmax(run["q_test"][pos], axis=1)  # the type predicted for each original alert

    X_attack = real_attack_rows(X_train, y_train, normal_index).to_numpy(dtype=np.float64)
    masks_all = np.load(os.path.join(paths["alerts"], "stage2_masks.npy"))
    attrs = {"masks": masks_all[np.asarray(sample["alert_index"])].astype(np.float64)}
    explainer, n_rows = lime_explainer(X_attack, cols, run["attack_names"], seed=args.seed, max_rows=st["lime_max_rows"])
    attrs["lime"], lime_secs = lime_matrix(explainer, X_rows, target, model.predict_proba, len(cols),
                                           st["lime_num_samples"], [row_seed(args.seed, p) for p in pos])
    background = kmeans_background(X_attack, k=st["kernel_k"], max_rows=st["kernel_max_rows"], seed=args.seed)
    nsamples = st["kernel_nsamples"] if st["kernel_nsamples"] == "auto" else int(st["kernel_nsamples"])
    attrs["kernelshap"], _, ks_secs = kernel_shap_column(model.predict_proba, X_rows, target, background,
                                                         [row_seed(args.seed, p) for p in pos], nsamples=nsamples)

    def explain_fn(method, rows, owner, seeds):
        labels = target[np.asarray(owner)]  # perturbed copies explain the original alert's type
        if method == "masks":
            return model.explain_masks(rows)
        if method == "lime":
            return lime_matrix(explainer, rows, labels, model.predict_proba, len(cols), st["lime_num_samples"], seeds)[0]
        return kernel_shap_column(model.predict_proba, rows, labels, background, seeds, nsamples=nsamples)[0]

    def predict_fn(Z, owner):
        return model.predict_proba(np.asarray(Z, dtype=np.float64))[np.arange(len(Z)), target[np.asarray(owner)]]

    def decision_fn(Z, owner):
        return np.argmax(model.predict_proba(np.asarray(Z, dtype=np.float64)), axis=1) == target[np.asarray(owner)]

    reference = np.median(X_attack, axis=0)
    records = evaluate_stage(
        "stage2", X_rows, explain_fn, predict_fn, decision_fn, attrs=attrs, signed=STAGE_METHODS["stage2"],
        sample=sample, reference=reference, std=X_attack.std(axis=0),
        fixed=fixed_columns(X_attack), base_seed=args.seed, slow={"lime", "kernelshap"},
    )
    p5 = load_json(os.path.join(paths["alerts"], "stage2_timing.json"))
    timings = {"masks": {"per_alert_s": p5["masks"]["per_alert_s"], "per_alert_from_batch": True},
               "lime": {"seconds": lime_secs, "statistics_rows": n_rows},
               "kernelshap": {"seconds": ks_secs, "background": f"k-means {st['kernel_k']} of <= {st['kernel_max_rows']} "
                                                              "real attack training rows",
                              "nsamples": st["kernel_nsamples"]},
               "proba_check_max_diff": diff,
               "reference_prediction": {"proba": {str(name): float(p) for name, p in
                                                  zip(run["attack_names"], model.predict_proba(reference[None, :])[0])}}}
    write_stage_outputs(paths, "stage2", records, attrs, timings)
    print(f"[STAGE2] {len(pos)} alerts | {len(records)} records | LIME mean {np.mean(lime_secs):.3f}s | "
          f"KernelSHAP mean {np.mean(ks_secs):.3f}s | proba check {diff:.1e}")


# ---------------------------------------------------------------- per-seed tables


def _add_all_group(df):
    return pd.concat([df, df.assign(group="all")], ignore_index=True)


def faithfulness_table(rec):
    df = _add_all_group(rec[rec.metric == "faithfulness"])
    g = df.groupby(["stage", "method", "k", "group"], sort=True)
    out = g.agg(n=("value", "size"), drop_mean=("value", "mean"), random_drop_mean=("random_drop", "mean"),
                share_better_than_random=("better_than_random", "mean")).reset_index()
    out["drop_minus_random"] = out["drop_mean"] - out["random_drop_mean"]
    return out


def agreement_table(rec):
    rows = []
    df = _add_all_group(rec[rec.metric.str.startswith("agreement")])
    for (stage, pair, group), d in df.groupby(["stage", "method", "group"], sort=True):
        jm, js, jn = mean_std(d[d.metric == "agreement_jaccard"]["value"])
        sp = d[d.metric == "agreement_spearman"]["value"]
        sm, ss, sn = mean_std(sp)
        rows.append({"stage": stage, "pair": pair, "group": group, "n": jn, "jaccard_mean": jm, "jaccard_std": js,
                     "spearman_mean": sm, "spearman_std": ss, "spearman_undefined": int(sp.isna().sum())})
    return pd.DataFrame(rows)


def stability_table(rec):
    rows = []
    df = _add_all_group(rec[rec.metric.str.startswith("stability")])
    for (stage, metric, method, group), d in df.groupby(["stage", "metric", "method", "group"], sort=True):
        m, s, _ = mean_std(d["value"])
        row = {"stage": stage, "kind": metric.replace("stability_", ""), "method": method, "group": group,
               "n_alerts": int(d["row_position"].nunique()), "n_pairs": int(len(d)), "jaccard_mean": m, "jaccard_std": s}
        if "decision_unchanged" in d and d["decision_unchanged"].notna().any():
            row["decision_unchanged"] = float(d["decision_unchanged"].mean())
            keep = (d["decision_unchanged"] == 1.0).to_numpy()
            row["n_same_decision"] = int(keep.sum())
            row["jaccard_same_decision"] = float(d["value"][keep].mean()) if keep.any() else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def timing_rows(stage, timing):
    rows = []
    for method, t in timing.items():
        if not isinstance(t, dict) or not ("seconds" in t or "per_alert_s" in t):
            continue
        if "seconds" in t:
            s = np.asarray(t["seconds"], dtype=np.float64)
            rows.append({"stage": stage, "method": method, "n": len(s), "mean_s": s.mean() if len(s) else np.nan,
                         "median_s": np.median(s) if len(s) else np.nan,
                         "p95_s": np.quantile(s, 0.95) if len(s) else np.nan, "per_alert_from_batch": False})
        else:
            rows.append({"stage": stage, "method": method, "n": np.nan, "mean_s": t["per_alert_s"], "median_s": np.nan,
                         "p95_s": np.nan, "per_alert_from_batch": True})
    return rows


def global_top_features(arrays, cols, top=GLOBAL_TOP, paper=None):
    """Top features per true attack type by mean |attribution| (masks: mean value)."""
    rows = []
    for (stage, method), (A, alert_groups_) in arrays.items():
        for g in sorted(set(alert_groups_)):
            if g == FALSE_ALARM:
                continue
            sel = np.asarray(alert_groups_) == g
            score = np.abs(A[sel]).mean(axis=0)
            order = topk(score, top)
            names = [cols[j] for j in order]
            row = {"stage": stage, "method": method, "attack_type": g, "n": int(sel.sum()),
                   "top_features": "; ".join(names), "scores": "; ".join(f"{score[j]:.4g}" for j in order)}
            if paper is not None and g in paper:
                shared = [c for c in names if c in set(paper[g])]
                row.update({"paper_overlap": len(shared), "paper_shared": "; ".join(shared)})
            rows.append(row)
    return pd.DataFrame(rows)


def cmd_aggregate_seed(args):
    paths = xai_paths(args.run_dir, args.seed)
    out = paths["xai"]
    class_names, normal_index = load_dataset_meta(args.data_dir)
    sample = load_json(os.path.join(out, "sample.json"))
    rec = pd.concat([pd.read_csv(os.path.join(out, f"{s}_records.csv")) for s in ("stage1", "stage2")], ignore_index=True)
    faithfulness_table(rec).to_csv(os.path.join(out, "faithfulness.csv"), index=False)
    agreement_table(rec).to_csv(os.path.join(out, "agreement.csv"), index=False)
    stability_table(rec).to_csv(os.path.join(out, "stability.csv"), index=False)
    timing = []
    for s in ("stage1", "stage2"):
        timing += timing_rows(s, load_json(os.path.join(out, f"{s}_timing.json")))
    pd.DataFrame(timing).to_csv(os.path.join(out, "timing.csv"), index=False)

    # global top features: TreeSHAP and masks over all alerts, KernelSHAP over the sample
    sel = load_json(os.path.join(paths["alerts"], "selection.json"))
    y_test = load_split_labels(args.data_dir, "Y_test.pkl")
    all_groups = alert_groups(y_test[np.asarray(sel["alert_positions"])], class_names, normal_index)
    cols = pd.read_pickle(os.path.join(args.data_dir, "X_val.pkl")).columns.tolist()
    arrays = {
        ("stage1", "treeshap"): (np.load(os.path.join(paths["alerts"], "stage1_shap.npy")), all_groups),
        ("stage2", "masks"): (np.load(os.path.join(paths["alerts"], "stage2_masks.npy")), all_groups),
        ("stage2", "kernelshap"): (np.load(os.path.join(out, "stage2_attributions.npz"))["kernelshap"],
                                   np.asarray(sample["group"], dtype=object)),
    }
    paper = load_json(args.paper_features) if args.paper_features else None
    global_top_features(arrays, cols, paper=paper).to_csv(os.path.join(out, "global_top_features.csv"), index=False)
    print(f"[AGGREGATE] seed {args.seed}: tables written to {out}")


# ---------------------------------------------------------------- summary over seeds


def across_seed_stability(seed_paths, y_test, class_names, normal_index):
    """Top-5 Jaccard between seeds for test rows that are alerts in every seed (TreeSHAP and masks)."""
    if len(seed_paths) < 2:
        return pd.DataFrame([{"note": "not available: fewer than 2 seeds"}])
    data = {}
    for seed, paths in seed_paths.items():
        sel = load_json(os.path.join(paths["alerts"], "selection.json"))
        pos = np.asarray(sel["alert_positions"], dtype=np.int64)
        run = load_run_arrays(paths)
        data[seed] = {"pos": {int(p): i for i, p in enumerate(pos)},
                      "treeshap": np.load(os.path.join(paths["alerts"], "stage1_shap.npy")),
                      "masks": np.load(os.path.join(paths["alerts"], "stage2_masks.npy")),
                      "type": np.asarray(run["original_ids"])[np.argmax(run["q_test"], axis=1)]}
    common = common_alert_rows([list(d["pos"]) for d in data.values()])
    groups = alert_groups(y_test[np.asarray(common, dtype=np.int64)], class_names, normal_index) if common else []
    rows = []
    for stage, method in (("stage1", "treeshap"), ("stage2", "masks")):
        vals = {g: [] for g in set(groups)}
        for j, p in enumerate(common):
            tops = [topk(np.abs(d[method][d["pos"][p]]), TOP_AGREE) for d in data.values()]
            for a, b in itertools.combinations(range(len(tops)), 2):
                vals[groups[j]].append(jaccard(tops[a], tops[b]))
        for g in sorted(vals) + ["all"]:
            v = sum(vals.values(), []) if g == "all" else vals[g]
            m, s, _ = mean_std(v)
            n_rows = len(common) if g == "all" else int(np.sum(np.asarray(groups) == g))
            rows.append({"stage": stage, "method": method, "group": g, "n_rows": n_rows, "n_seeds": len(data),
                         "jaccard_mean": m, "jaccard_std": s})
    same_type = [len({int(d["type"][p]) for d in data.values()}) == 1 for p in common]
    rows.append({"stage": "stage2", "method": "predicted_type", "group": "all", "n_rows": len(common),
                 "n_seeds": len(data), "same_type_share": float(np.mean(same_type)) if common else float("nan")})
    return pd.DataFrame(rows)


def reference_notes(preds):
    """Notes on what the models predict for the deletion reference row.

    preds: {seed: {"stage1": {"p_attack", "threshold"}, "stage2": {"proba": {type: p}}}} (either stage may be missing).
    """
    seeds = sorted(preds)
    notes = []
    s1 = [(s, preds[s]["stage1"]) for s in seeds if preds[s].get("stage1")]
    if s1:
        ps = ", ".join(f"{r['p_attack']:.3f}" for _, r in s1)
        above = [s for s, r in s1 if r["p_attack"] >= r["threshold"]]
        state = ("above the alert threshold in every seed" if len(above) == len(s1) else
                 "below the alert threshold in every seed" if not above else
                 f"above the alert threshold in seeds {above}")
        notes.append(f"Stage 1 deletion reference: p(attack) = {ps} over seeds {[s for s, _ in s1]}, {state}.")
    s2 = []
    for s in seeds:
        proba = (preds[s].get("stage2") or {}).get("proba")
        if proba:
            name = max(proba, key=proba.get)
            s2.append((s, name, proba[name]))
    if any(p >= 0.5 for _, _, p in s2):
        names = {n for _, n, _ in s2}
        if len(names) == 1:
            ps = ", ".join(f"{p:.3f}" for _, _, p in s2)
            notes.append(f"Stage 2 deletion reference is predicted as {names.pop()} (p = {ps} over seeds "
                         f"{[s for s, _, _ in s2]}); deletion is not informative for alerts of that type.")
        else:
            per = "; ".join(f"seed {s}: {n} {p:.3f}" for s, n, p in s2)
            notes.append(f"Stage 2 deletion reference is predicted as an attack type ({per}); deletion is not "
                         "informative for alerts of the predicted type.")
    return notes


def identical_stage1(seed_paths):
    """True when every seed's saved Stage 1 test probabilities are identical."""
    arrays = [load_run_arrays(p)["p_test"] for p in seed_paths.values()]
    return len(arrays) > 1 and all(np.array_equal(arrays[0], a) for a in arrays[1:])


def over_seeds(tables, keys, value_cols, count_col):
    """Mean and std over seeds of per-seed values; count = mean count per seed."""
    df = pd.concat([t.assign(seed=s) for s, t in tables.items()], ignore_index=True)
    rows = []
    for key, d in df.groupby(keys, sort=True):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,)))
        row["n_seeds"] = int(d["seed"].nunique())
        row[f"{count_col}_per_seed"] = float(d[count_col].mean())
        for c in value_cols:
            m, s, _ = mean_std(d[c].tolist())
            row[f"{c}_mean"], row[f"{c}_std"] = m, s
        rows.append(row)
    return pd.DataFrame(rows)


def fmt_pm(m, s):
    return "–" if pd.isna(m) else f"{m:.3f} ± {s:.3f}"


def group_label(g, groups_info):
    info = groups_info.get(g)
    if g == "all" or info is None:
        return g
    mark = "*" if (info.get("test_rows") or 0) < RARE_TEST_ROWS else ""
    return f"{g}{mark} (n={info['sampled']})"


def markdown(df, columns, headers):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in columns) + " |")
    return "\n".join(lines)


def cmd_summary(args):
    config, found = seed_dirs(args.run_dir, args.seeds)
    out = os.path.join(config, "xai_summary")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "CODE_SHA"), "w") as f:
        f.write(code_sha() + "\n")
    class_names, normal_index = load_dataset_meta(args.data_dir)
    y_test = load_split_labels(args.data_dir, "Y_test.pkl")
    seed_paths = {s: xai_paths(args.run_dir, s) for s in found}
    tables = {name: {s: pd.read_csv(os.path.join(p["xai"], f"{name}.csv")) for s, p in seed_paths.items()}
              for name in ("faithfulness", "agreement", "stability", "timing", "global_top_features")}
    groups_info = load_json(os.path.join(seed_paths[min(found)]["xai"], "sample.json"))["groups"]

    faith = over_seeds(tables["faithfulness"], ["stage", "method", "k", "group"],
                       ["drop_mean", "random_drop_mean", "drop_minus_random", "share_better_than_random"], "n")
    agree = over_seeds(tables["agreement"], ["stage", "pair", "group"], ["jaccard_mean", "spearman_mean"], "n")
    stab_cols = pd.concat(tables["stability"].values()).columns
    stab = over_seeds(tables["stability"], ["stage", "kind", "method", "group"],
                      ["jaccard_mean"] + [c for c in ("decision_unchanged", "jaccard_same_decision", "n_same_decision")
                                          if c in stab_cols], "n_alerts")
    timing = over_seeds({s: t.fillna({"n": 0}) for s, t in tables["timing"].items()}, ["stage", "method"],
                        ["mean_s", "median_s", "p95_s"], "n")
    across = across_seed_stability(seed_paths, y_test, class_names, normal_index)
    for name, df in (("faithfulness", faith), ("agreement", agree), ("stability", stab), ("timing", timing),
                     ("stability_across_seeds", across)):
        df.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    pd.concat([t.assign(seed=s) for s, t in tables["global_top_features"].items()]).to_csv(
        os.path.join(out, "global_top_features.csv"), index=False)

    # tables.md
    lab = lambda g: group_label(g, groups_info)  # noqa: E731
    md = [f"# Explanation quality — {args.run_dir}", "",
          f"Seeds: {sorted(found)}. Values are mean ± std over seeds of the per-seed means; n = sampled alerts per "
          f"seed (groups marked * have fewer than {RARE_TEST_ROWS} test rows). Deletion reference: median of the "
          "stage's real training rows; random = mean of 10 random feature sets of the same size.", ""]
    f5 = faith[faith.k == 3].copy()
    f5["group"] = f5["group"].map(lab)
    for c in ("drop_mean", "random_drop_mean", "share_better_than_random"):
        f5[c] = [fmt_pm(m, s) for m, s in zip(f5[f"{c}_mean"], f5[f"{c}_std"])]
    md += ["## Faithfulness (deletion of the top 3 features)", "",
           markdown(f5, ["stage", "method", "group", "drop_mean", "random_drop_mean", "share_better_than_random"],
                    ["Stage", "Method", "Group", "Output drop", "Random drop", "Share > random"]), ""]
    preds = {}
    for s, p in seed_paths.items():
        for stage in ("stage1", "stage2"):
            ref = load_json(os.path.join(p["xai"], f"{stage}_timing.json")).get("reference_prediction")
            if ref:
                preds.setdefault(s, {})[stage] = ref
    for note in reference_notes(preds):
        md += [note, ""]
    fa = faith[faith.group == "all"].copy()
    fa["k"] = fa["k"].astype(int)
    fa["drop"] = [fmt_pm(m, s) for m, s in zip(fa["drop_mean_mean"], fa["drop_mean_std"])]
    fa["random"] = [fmt_pm(m, s) for m, s in zip(fa["random_drop_mean_mean"], fa["random_drop_mean_std"])]
    md += ["## Faithfulness by k (all sampled alerts)", "",
           markdown(fa, ["stage", "method", "k", "drop", "random"], ["Stage", "Method", "k", "Output drop", "Random drop"]), ""]
    ag = agree.copy()
    ag["group"] = ag["group"].map(lab)
    ag["jac"] = [fmt_pm(m, s) for m, s in zip(ag["jaccard_mean_mean"], ag["jaccard_mean_std"])]
    ag["rho"] = [fmt_pm(m, s) for m, s in zip(ag["spearman_mean_mean"], ag["spearman_mean_std"])]
    md += ["## Agreement between methods", "",
           markdown(ag, ["stage", "pair", "group", "jac", "rho"], ["Stage", "Methods", "Group", "Top-5 Jaccard", "Spearman ρ"]), ""]
    sb = stab[stab.group == "all"].copy()
    sb["jac"] = [fmt_pm(m, s) for m, s in zip(sb["jaccard_mean_mean"], sb["jaccard_mean_std"])]
    for col, src in (("dec", "decision_unchanged"), ("jac_same", "jaccard_same_decision")):
        if f"{src}_mean" in sb:
            sb[col] = [fmt_pm(m, s) for m, s in zip(sb[f"{src}_mean"], sb[f"{src}_std"])]
        else:
            sb[col] = "–"
    sb["n_same"] = ([("–" if pd.isna(v) else f"{v:.0f}") for v in sb["n_same_decision_mean"]]
                    if "n_same_decision_mean" in sb else "–")
    md += ["## Stability (all sampled alerts)", "",
           markdown(sb, ["stage", "kind", "method", "n_alerts_per_seed", "jac", "dec", "jac_same", "n_same"],
                    ["Stage", "Kind", "Method", "Alerts per seed", "Top-5 Jaccard", "Decision unchanged",
                     "Top-5 Jaccard (decision unchanged)", "Copies with decision unchanged per seed"]), "",
           "Perturbation rows: the last two columns use only the noisy copies that keep the original decision, "
           "so a low value there is not caused by copies that crossed the decision threshold.", ""]
    if "jaccard_mean" in across:
        ac = across[across["jaccard_mean"].notna()].copy()
        ac["group"] = [g if g == "all" else f"{g} (n={n})" for g, n in zip(ac["group"], ac["n_rows"])]
        ac["jac"] = [fmt_pm(m, s) for m, s in zip(ac["jaccard_mean"], ac["jaccard_std"])]
        md += ["## Stability across model seeds (rows that are alerts in every seed)", "",
               markdown(ac, ["stage", "method", "group", "jac"], ["Stage", "Method", "Group", "Top-5 Jaccard"]), ""]
        if identical_stage1(seed_paths):
            md += ["Stage 1 gives identical probabilities in every seed (the LightGBM model does not depend on the "
                   "seed: no row or feature subsampling), so its across-seed stability is 1 by construction.", ""]
        st_row = across[across["method"] == "predicted_type"]
        if len(st_row):
            md += [f"Same Stage 2 type in every seed: {st_row['same_type_share'].iloc[0]:.3f} of "
                   f"{int(st_row['n_rows'].iloc[0])} rows.", ""]
    else:
        md += ["## Stability across model seeds", "", "Not available: fewer than 2 seeds.", ""]
    tm = timing.copy()
    tm["mean"] = [fmt_pm(m * 1000, s * 1000) for m, s in zip(tm["mean_s_mean"], tm["mean_s_std"])]
    md += ["## Time per alert (ms)", "", markdown(tm, ["stage", "method", "mean"], ["Stage", "Method", "Mean ± std over seeds"]),
           "", "TreeSHAP and masks: batch time / alerts.", ""]
    gt = tables["global_top_features"][min(found)]
    md += [f"## Top {GLOBAL_TOP} features per attack type (seed {min(found)})", "",
           markdown(gt, ["stage", "method", "attack_type", "n", "top_features"] + (["paper_overlap"] if "paper_overlap" in gt else []),
                    ["Stage", "Method", "Attack type", "n", "Top features"] + (["Overlap with [A]"] if "paper_overlap" in gt else [])), ""]
    with open(os.path.join(out, "tables.md"), "w") as f:
        f.write("\n".join(md))
    print(f"[SUMMARY] seeds {sorted(found)} -> {out}")


# ---------------------------------------------------------------- orchestrator


def cmd_run(args):
    config, found = seed_dirs(args.run_dir, args.seeds)
    py, here = sys.executable, os.path.abspath(__file__)
    common = ["--run-dir", args.run_dir, "--data-dir", args.data_dir]
    sample_opts = ["--per-class", str(args.per_class), "--stability-per-class", str(args.stability_per_class),
                   "--lime-samples", str(args.lime_samples), "--lime-max-rows", str(args.lime_max_rows),
                   "--kernel-k", str(args.kernel_k), "--kernel-max-rows", str(args.kernel_max_rows),
                   "--kernel-nsamples", str(args.kernel_nsamples)]
    paper = ["--paper-features", args.paper_features] if args.paper_features else []
    t0 = time.time()
    for seed in found:
        xai_dir = xai_paths(args.run_dir, seed)["xai"]
        os.makedirs(xai_dir, exist_ok=True)
        with open(os.path.join(xai_dir, "CODE_SHA"), "w") as f:
            f.write(code_sha() + "\n")
        steps = []
        for name in ("sample", "stage1", "stage2", "aggregate-seed"):
            extra = sample_opts if name == "sample" else paper if name == "aggregate-seed" else []
            steps.append((name, [py, here, name, *common, "--seed", str(seed), *extra],
                          os.path.join(xai_dir, f"{name}.log")))
        failed = run_steps(steps)
        if failed:
            name, code, tail = failed
            raise SystemExit(f"Seed {seed}: step '{name}' failed with exit code {code}. Last log lines:\n{tail}")
        for _, _, log in steps:
            with open(log) as f:
                print("".join(line for line in f if line.startswith("[")), end="")
    summary = [("summary", [py, here, "summary", *common, "--seeds", *map(str, found)],
                os.path.join(config, "xai_summary.log"))]
    failed = run_steps(summary)
    if failed:
        raise SystemExit(f"Summary failed:\n{failed[2]}")
    print(f"Explanation quality for seeds {list(found)} in {time.time() - t0:.0f}s -> {os.path.join(config, 'xai_summary')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    cmds = {"run": cmd_run, "sample": cmd_sample, "stage1": cmd_stage1, "stage2": cmd_stage2,
            "aggregate-seed": cmd_aggregate_seed, "summary": cmd_summary}
    for name, fn in cmds.items():
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--run-dir", required=True, help="two_stage.py run output folder with alert explanations")
        p.add_argument("--data-dir", required=True)
        if name in ("run", "summary"):
            p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: every seed with alerts/")
        else:
            p.add_argument("--seed", type=int, required=True)
        if name in ("run", "sample"):
            p.add_argument("--per-class", type=int, default=50, help="sampled alerts per true class")
            p.add_argument("--stability-per-class", type=int, default=10, help="alerts per class for slow stability runs")
            p.add_argument("--lime-samples", type=int, default=2000)
            p.add_argument("--lime-max-rows", type=int, default=5000)
            p.add_argument("--kernel-k", type=int, default=20)
            p.add_argument("--kernel-max-rows", type=int, default=2000)
            p.add_argument("--kernel-nsamples", default="auto")
        if name in ("run", "aggregate-seed"):
            p.add_argument("--paper-features", default=None,
                           help="JSON {attack type: [feature names]} from [A], entered by hand; adds an overlap column")
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
