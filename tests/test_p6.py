"""Unit tests for the explanation quality metrics: deletion test, agreement, perturbation, sampling, alignment
across seeds and seeded KernelSHAP.

Synthetic data only; no LightGBM or PyTorch model is used.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

FRAMEWORK = os.path.join(os.path.dirname(__file__), "..", "Framework")
sys.path.insert(0, FRAMEWORK)

import xai_metrics as xm  # noqa: E402
from alert_explainer import real_attack_rows  # noqa: E402
from Shap_Lime import kernel_shap_column, kmeans_background  # noqa: E402


def _logistic(w):
    def predict(Z):
        p = 1 / (1 + np.exp(-(np.asarray(Z, dtype=np.float64) @ w)))
        return np.column_stack([1 - p, p])
    return predict


# ---------------------------------------------------------------- small helpers


def test_topk_jaccard_spearman():
    assert xm.topk([0.1, 5, 3, 5], 2).tolist() == [1, 3]
    assert xm.jaccard([1, 2, 3], [2, 3, 4]) == pytest.approx(0.5)
    assert xm.jaccard([], []) == 1.0
    assert xm.spearman_abs([1, -2, 3], [0.1, 0.2, 0.3]) == pytest.approx(1.0)
    assert np.isnan(xm.spearman_abs([1, 1, 1], [1, 2, 3]))


def test_delete_uses_reference_in_the_right_columns():
    row = np.array([1.0, 2.0, 3.0, 4.0])
    ref = np.array([10.0, 20.0, 30.0, 40.0])
    out = xm.delete(row, np.array([1, 3]), ref)
    assert out.tolist() == [1.0, 20.0, 3.0, 40.0]
    assert row.tolist() == [1.0, 2.0, 3.0, 4.0]


def test_perturb_seeded_scale_and_fixed_columns():
    X = np.column_stack([np.arange(100.0), np.r_[np.zeros(50), np.ones(50)], np.full(100, 3.0), np.linspace(0, 1, 100)])
    fixed = xm.fixed_columns(X)
    assert fixed.tolist() == [False, True, True, False]
    std = X.std(axis=0)
    row = X[10]
    a, b = xm.perturb(row, std, fixed, seed=7), xm.perturb(row, std, fixed, seed=7)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, xm.perturb(row, std, fixed, seed=8))
    assert a[1] == row[1] and a[2] == row[2]
    noise = np.array([xm.perturb(row, std, fixed, seed=s)[0] - row[0] for s in range(2000)])
    assert noise.std() == pytest.approx(0.01 * std[0], rel=0.1)


def test_sample_per_group_caps_small_groups_nested():
    groups = np.array(["DoS"] * 100 + ["U2R"] * 3 + ["false_alarm"] * 40)
    s = xm.sample_per_group(groups, per_class=10, stability_per_class=4, seed=1)
    assert s == xm.sample_per_group(groups, per_class=10, stability_per_class=4, seed=1)
    assert [len(s[g]["sample"]) for g in ("DoS", "U2R", "false_alarm")] == [10, 3, 10]
    assert s["U2R"]["available"] == 3
    for g, v in s.items():
        assert set(v["stability"]) <= set(v["sample"])
        assert all(groups[i] == g for i in v["sample"])
    assert len(s["DoS"]["stability"]) == 4 and len(s["U2R"]["stability"]) == 3


def test_common_alert_rows():
    assert xm.common_alert_rows([[1, 5, 9, 12], [5, 9, 1], [9, 1, 7]]) == [1, 9]
    assert xm.common_alert_rows([]) == []


def test_row_seed_independent_of_other_rows():
    assert xm.row_seed(42, 1000) == xm.row_seed(42, 1000)
    assert len({xm.row_seed(42, p, copy=c) for p in range(50) for c in range(6)}) == 300


# ---------------------------------------------------------------- deletion and evaluate_stage


def _stage_inputs(seed=0, n=12, f=8):
    rng = np.random.default_rng(seed)
    w = np.array([3.0, -2.0, 1.5, 0.0, 0.0, 0.5, 0.0, 0.0])[:f]
    X = rng.normal(size=(n, f))
    reference = np.zeros(f)
    contrib = (X - reference) * w  # exact attribution of the logit for a linear model
    sample = {"group": ["a"] * (n // 2) + ["b"] * (n - n // 2), "row_position": list(range(100, 100 + n)),
              "stability": [i % 2 == 0 for i in range(n)]}
    return X, w, contrib, sample, reference


def test_deletion_true_attributions_beat_random():
    X, w, contrib, sample, reference = _stage_inputs()
    predict = _logistic(w)
    calls = []

    def explain_fn(method, rows, owner, seeds):
        calls.append((method, np.asarray(owner).tolist()))
        return (np.asarray(rows) - reference) * w

    recs = xm.evaluate_stage(
        "stage1", X, explain_fn,
        predict_fn=lambda Z, owner: predict(Z)[:, 1],
        decision_fn=lambda Z, owner: np.ones(len(Z), dtype=bool),
        attrs={"exact": contrib, "noise": np.random.default_rng(3).normal(size=contrib.shape)},
        signed={"exact": True, "noise": True}, sample=sample, reference=reference,
        std=X.std(axis=0), fixed=np.zeros(X.shape[1], dtype=bool), base_seed=1, slow=set(),
    )
    df = pd.DataFrame(recs)
    faith = df[df.metric == "faithfulness"]
    assert len(faith) == len(X) * len(xm.KS) * 2
    exact = faith[(faith.method == "exact") & (faith.k == 3)]
    assert (exact["value"] >= exact["random_drop"] - 1e-12).all()
    assert exact["value"].mean() > faith[(faith.method == "noise") & (faith.k == 3)]["value"].mean()
    # the drop is computed against the right deletion: k=1 removes the largest positive contribution
    i = 0
    j = int(np.argmax(contrib[i]))
    expected = predict(X[i:i + 1])[0, 1] - predict(xm.delete(X[i], [j], reference)[None, :])[0, 1]
    got = faith[(faith.method == "exact") & (faith.k == 1) & (faith.row_position == 100)]["value"].iloc[0]
    assert got == pytest.approx(expected)
    # agreement records for the single pair, perturbation stability for every alert x copy
    assert set(df[df.metric == "agreement_jaccard"]["method"]) == {"exact|noise"}
    assert (df.metric == "stability_perturbation").sum() == 2 * len(X) * xm.N_COPIES


def test_perturbed_copies_explain_the_original_alert():
    """The owner passed to explain_fn is the original alert, also when the copy's decision changes."""
    X, w, contrib, sample, reference = _stage_inputs()
    owners = []

    def explain_fn(method, rows, owner, seeds):
        owners.append(np.asarray(owner))
        return contrib[np.asarray(owner)]

    recs = xm.evaluate_stage(
        "stage2", X, explain_fn,
        predict_fn=lambda Z, owner: np.full(len(Z), 0.5),
        decision_fn=lambda Z, owner: np.zeros(len(Z), dtype=bool),  # every copy flips its decision
        attrs={"m": contrib}, signed={"m": False}, sample=sample, reference=reference,
        std=X.std(axis=0), fixed=np.zeros(X.shape[1], dtype=bool), base_seed=1, slow={"m"},
    )
    stab = pd.DataFrame(recs).query("metric == 'stability_perturbation'")
    ids = np.flatnonzero(sample["stability"])
    assert owners[0].tolist() == np.repeat(ids, xm.N_COPIES).tolist()
    assert (stab["decision_unchanged"] == 0).all()
    assert (stab["value"] == 1.0).all()  # same attributions as the original alert -> Jaccard 1


# ---------------------------------------------------------------- KernelSHAP and real rows


def _multiclass_predict(f=12, k=3, seed=0):
    W = np.random.default_rng(seed).normal(size=(f, k))

    def predict(Z):
        z = np.asarray(Z, dtype=np.float64) @ W
        e = np.exp(z - z.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
    return predict


def test_kernel_shap_seeded_order_independent_additive():
    rng = np.random.default_rng(0)
    X_real = rng.normal(size=(300, 12))
    rows = rng.normal(size=(3, 12))
    predict = _multiclass_predict()
    cols = np.argmax(predict(rows), axis=1)
    bg = kmeans_background(X_real, k=10, seed=1)
    seeds = [11, 22, 33]
    np.random.seed(123)
    before = np.random.get_state()[1].copy()
    v1, b1, _ = kernel_shap_column(predict, rows, cols, bg, seeds, nsamples=200)
    assert np.array_equal(np.random.get_state()[1], before)  # global state restored
    v2, _, _ = kernel_shap_column(predict, rows, cols, bg, seeds, nsamples=200)
    assert np.array_equal(v1, v2)
    v3, _, _ = kernel_shap_column(predict, rows[::-1], cols[::-1], bg, seeds[::-1], nsamples=200)
    assert np.array_equal(v1, v3[::-1])
    v4, _, _ = kernel_shap_column(predict, rows, cols, bg, [1, 2, 3], nsamples=200)
    assert not np.allclose(v1, v4)
    out = predict(rows)[np.arange(3), cols]
    assert np.allclose(v1.sum(axis=1) + b1, out, atol=1e-6)


def test_kmeans_background_from_real_rows_only():
    X = pd.DataFrame(np.r_[np.random.default_rng(0).normal(size=(60, 3)), np.full((40, 3), 100.0)], columns=list("abc"))
    y = np.r_[np.ones(60, dtype=int), np.zeros(40, dtype=int)]  # rows labelled 0 stand for the normal class
    real = real_attack_rows(X, y, normal_index=0)
    assert len(real) == 60
    bg = kmeans_background(real, k=5, max_rows=50, seed=3)
    assert bg.data.shape == (5, 3)
    assert bg.data.max() < 10  # no point near the normal rows at 100
    bg2 = kmeans_background(real, k=5, max_rows=50, seed=3)
    assert np.array_equal(bg.data, bg2.data)


def test_metrics_never_resample():
    with open(os.path.join(FRAMEWORK, "xai_metrics.py")) as f:
        src = f.read()
    for name in ("resample_attacks", "resample_with_normal", "prep_utils"):
        assert name not in src


# ---------------------------------------------------------------- tables


def test_tables_and_global_top_features():
    rec = pd.DataFrame([
        {"stage": "s", "metric": "faithfulness", "method": "m", "k": 1, "group": "a", "row_position": 1,
         "value": 0.5, "random_drop": 0.1, "better_than_random": 1.0},
        {"stage": "s", "metric": "faithfulness", "method": "m", "k": 1, "group": "b", "row_position": 2,
         "value": 0.1, "random_drop": 0.2, "better_than_random": 0.0},
        {"stage": "s", "metric": "agreement_jaccard", "method": "m|n", "group": "a", "row_position": 1, "value": 0.4},
        {"stage": "s", "metric": "agreement_spearman", "method": "m|n", "group": "a", "row_position": 1,
         "value": float("nan")},
    ])
    f = xm.faithfulness_table(rec)
    allrow = f[f.group == "all"].iloc[0]
    assert allrow["n"] == 2 and allrow["drop_mean"] == pytest.approx(0.3)
    assert allrow["share_better_than_random"] == pytest.approx(0.5)
    a = xm.agreement_table(rec)
    assert a[a.group == "a"]["spearman_undefined"].iloc[0] == 1

    A = np.array([[1.0, -5.0, 0.0], [2.0, -4.0, 0.1], [9.0, 0.0, 0.0]])
    groups = np.array(["DoS", "DoS", "false_alarm"], dtype=object)
    g = xm.global_top_features({("s", "m"): (A, groups)}, ["x", "y", "z"], top=2, paper={"DoS": ["y", "q"]})
    assert len(g) == 1  # false alarms are not an attack type
    row = g.iloc[0]
    assert row["top_features"] == "y; x" and row["n"] == 2 and row["paper_overlap"] == 1


def test_stability_jaccard_on_copies_with_unchanged_decision():
    rows = [(0.2, 0.0), (0.4, 1.0), (0.8, 1.0), (0.1, 0.0)]
    rec = pd.DataFrame(
        [{"stage": "s", "metric": "stability_perturbation", "method": "m", "group": "a", "row_position": 1,
          "value": v, "decision_unchanged": d} for v, d in rows]
        + [{"stage": "s", "metric": "stability_perturbation", "method": "q", "group": "a", "row_position": 1,
            "value": 0.3, "decision_unchanged": 0.0}]
        + [{"stage": "s", "metric": "stability_lime_seed", "method": "m", "group": "a", "row_position": 1,
            "value": 0.5, "decision_unchanged": float("nan")}])
    t = xm.stability_table(rec)
    r = t[(t.kind == "perturbation") & (t.method == "m") & (t.group == "all")].iloc[0]
    assert r["jaccard_mean"] == pytest.approx(0.375)
    assert r["decision_unchanged"] == pytest.approx(0.5)
    assert r["n_same_decision"] == 2 and r["jaccard_same_decision"] == pytest.approx(0.6)
    none_kept = t[(t.kind == "perturbation") & (t.method == "q") & (t.group == "all")].iloc[0]
    assert none_kept["n_same_decision"] == 0 and np.isnan(none_kept["jaccard_same_decision"])
    seed_row = t[(t.kind == "lime_seed") & (t.group == "all")].iloc[0]
    assert np.isnan(seed_row["jaccard_same_decision"])


def test_reference_notes():
    preds = {42: {"stage1": {"p_attack": 0.001, "threshold": 0.01},
                  "stage2": {"proba": {"DoS": 1.0, "Probe": 0.0}}},
             43: {"stage1": {"p_attack": 0.002, "threshold": 0.01},
                  "stage2": {"proba": {"DoS": 0.78, "Probe": 0.22}}}}
    notes = xm.reference_notes(preds)
    assert "p(attack) = 0.001, 0.002" in notes[0] and "below the alert threshold in every seed" in notes[0]
    assert "predicted as DoS (p = 1.000, 0.780 over seeds [42, 43])" in notes[1]
    mixed = {42: {"stage2": {"proba": {"DoS": 0.9, "Probe": 0.1}}},
             43: {"stage2": {"proba": {"DoS": 0.2, "Probe": 0.8}}}}
    assert "seed 42: DoS 0.900; seed 43: Probe 0.800" in xm.reference_notes(mixed)[0]
    flat = {42: {"stage2": {"proba": {"DoS": 0.4, "Probe": 0.3, "R2L": 0.3}}}}
    assert xm.reference_notes(flat) == []
    assert xm.timing_rows("s", {"reference_prediction": {"p_attack": 0.1}, "proba_check_max_diff": 0.0}) == []
