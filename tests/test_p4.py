"""Unit tests for the experiment code: binary labels, threshold metrics, resampling target, threshold sweep,
validation-only tuning data, tuning grid and selection rules.

Synthetic data only; no model is trained here.
"""

import builtins
import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

FRAMEWORK = os.path.join(os.path.dirname(__file__), "..", "Framework")
sys.path.insert(0, FRAMEWORK)

from All_models import (  # noqa: E402
    BINARY_CLASS_NAMES,
    evaluate_predictions,
    threshold_metrics,
    to_binary_labels,
)
from p4_report import choose_e1, choose_e2, choose_p0, latest_rows, tie_set  # noqa: E402
from p4_tune import DEFAULT_CONFIG, _tabnet_params, grid_configs, load_tuning_data, pick_best  # noqa: E402
from prep_utils import resample_attacks, resample_with_normal  # noqa: E402
from stage2 import attack_subset  # noqa: E402
from threshold_sweep import find_config_dir, rare_attack_classes, sweep_seed  # noqa: E402
from two_stage import binary_rates, compose, select_threshold  # noqa: E402


# ---------------------------------------------------------------- E1


@pytest.mark.parametrize("normal_index", [0, 2])
def test_binary_labels(normal_index):
    y = np.array([0, 1, 2, 3, 2, 0])
    yb = to_binary_labels(y, normal_index)
    assert yb.tolist() == [int(v != normal_index) for v in y]
    assert BINARY_CLASS_NAMES.index("normal") == 0


def test_threshold_metrics_match_threshold_rule():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    p = np.clip(0.4 * y + rng.normal(0.3, 0.2, 400), 0, 1)
    thr = select_threshold(y, p, 0.05)
    m = threshold_metrics(y, p, thr["threshold"])
    fnr, fpr = binary_rates(y, p, thr["threshold"])
    assert m["thr_bin_fnr"] == pytest.approx(fnr) and m["thr_bin_fpr"] == pytest.approx(fpr)
    assert m["thr_bin_fnr"] == pytest.approx(thr["val_fnr"]) and m["thr_bin_fpr"] == pytest.approx(thr["val_fpr"])
    assert set(m) == {f"thr_{k}" for k in ("bin_fnr", "bin_fpr", "bin_precision", "bin_recall", "bin_f1", "macro_f1", "mcc")}


@pytest.mark.parametrize("first, second", [("two_stage", "All_models"), ("All_models", "two_stage")])
def test_modules_import_in_either_order(first, second):
    code = f"import sys; sys.path.insert(0, {os.path.abspath(FRAMEWORK)!r}); import {first}; import {second}"
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_two_stage_script_starts():
    r = subprocess.run([sys.executable, os.path.join(FRAMEWORK, "two_stage.py"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---------------------------------------------------------------- resampling target


def _imbalanced(normal_index):
    rng = np.random.default_rng(0)
    sizes = {normal_index: 300, **{c: n for c, n in zip([c for c in range(4) if c != normal_index], [60, 20, 8])}}
    y = np.concatenate([[c] * n for c, n in sorted(sizes.items())])
    X = pd.DataFrame(rng.normal(size=(len(y), 3)) + y[:, None], columns=["a", "b", "c"],
                     index=rng.permutation(len(y)) + 1000)
    return X, y


@pytest.mark.parametrize("method", ["smote", "kmeans_smote"])
@pytest.mark.parametrize("normal_index", [0, 2])
def test_single_stage_resampling_uses_attack_rows_only(method, normal_index):
    X, y = _imbalanced(normal_index)
    X_out, y_out, syn, log = resample_with_normal(X, y, normal_index, method, seed=3, kmeans_clusters=4)
    counts = np.bincount(y_out, minlength=4)
    assert counts[normal_index] == 300  # normal rows never resampled
    assert all(counts[c] == 60 for c in range(4) if c != normal_index)  # largest attack class
    pd.testing.assert_frame_equal(X_out.iloc[: len(y)], X)  # originals first and unchanged
    assert not syn[: len(y)].any() and syn[len(y):].all()
    assert not X_out.index.duplicated().any()
    assert [e["class"] for e in log] == [0, 1, 2, 3]

    # the synthetic rows are exactly those Stage 2 creates from the same attack rows
    ids = [c for c in range(4) if c != normal_index]
    X_att, y_att = attack_subset(X, y, normal_index, ids)
    Xs, ys, syn2, _ = resample_attacks(X_att, y_att, method, seed=3, kmeans_clusters=4)
    np.testing.assert_array_equal(X_out[syn].to_numpy(), Xs[syn2].to_numpy())
    np.testing.assert_array_equal(y_out[syn], np.asarray(ids)[ys[syn2]])


def test_single_stage_resampling_none_is_identity():
    X, y = _imbalanced(0)
    X_out, y_out, syn, _ = resample_with_normal(X, y, 0, "none", seed=0)
    pd.testing.assert_frame_equal(X_out, X)
    assert (y_out == y).all() and not syn.any()


# ---------------------------------------------------------------- E4 sweep


def _sweep_inputs(seed=0):
    rng = np.random.default_rng(seed)
    names, normal_index, original_ids = ["DoS", "Normal", "Probe", "R2L"], 1, [0, 2, 3]
    y = {s: rng.choice(4, size=300, p=[0.3, 0.4, 0.2, 0.1]) for s in ("val", "test")}
    p = {s: np.clip(0.5 * (y[s] != normal_index) + rng.normal(0.25, 0.2, 300), 0, 1) for s in y}
    q = {s: rng.dirichlet(np.ones(3), size=300) for s in y}
    return y, p, q, original_ids, names, normal_index


def test_sweep_matches_composition_at_budget():
    y, p, q, original_ids, names, normal_index = _sweep_inputs()
    rows = sweep_seed(y, p, q, original_ids, names, normal_index, [0.01, 0.1])
    assert len(rows) == 4
    thr = select_threshold((y["val"] != normal_index).astype(int), p["val"], 0.01)
    pred, proba, _, _ = compose(p["test"], q["test"], original_ids, 4, normal_index, thr["threshold"])
    expected = evaluate_predictions(y["test"], pred, proba, names, normal_index, verbose=False, report=False)
    row = next(r for r in rows if r["budget"] == 0.01 and r["split"] == "test")
    assert row["threshold"] == thr["threshold"]
    for k, v in expected.items():
        if k != "confusion_matrix":
            assert row[k] == pytest.approx(v, nan_ok=True)
    assert all(np.isfinite(r["threshold"]) for r in rows)


def test_sweep_larger_budget_never_raises_threshold():
    y, p, q, original_ids, names, normal_index = _sweep_inputs(3)
    rows = [r for r in sweep_seed(y, p, q, original_ids, names, normal_index, [0.001, 0.01, 0.1]) if r["split"] == "val"]
    thresholds = [r["threshold"] for r in rows]
    assert thresholds == sorted(thresholds, reverse=True)
    assert all(r["bin_fpr"] <= r["budget"] for r in rows if r["rule"] == "min_threshold_within_max_fpr")


def test_rare_classes():
    y = np.array([0] * 1000 + [1] * 900 + [2] * 40 + [3] * 60)
    assert rare_attack_classes(y, ["Normal", "DoS", "R2L", "Probe"], 0) == ["R2L"]


def test_find_config_dir(tmp_path):
    cfg = tmp_path / "lgbm__tabnet_none"
    (cfg / "seed42" / "stage1").mkdir(parents=True)
    assert find_config_dir(str(cfg)) == str(cfg)
    assert find_config_dir(str(tmp_path)) == str(cfg)
    (tmp_path / "other" / "seed1" / "stage1").mkdir(parents=True)
    with pytest.raises(SystemExit):
        find_config_dir(str(tmp_path))


# ---------------------------------------------------------------- E2 tuning


def _write_split(d, name, obj):
    with open(os.path.join(d, name), "wb") as f:
        pickle.dump(obj, f)


def test_tuning_data_never_opens_test_files(tmp_path, monkeypatch):
    d = str(tmp_path)
    rng = np.random.default_rng(0)
    for split, n in (("train", 40), ("val", 20)):
        _write_split(d, f"X_{split}.pkl", pd.DataFrame(rng.normal(size=(n, 2)), columns=["a", "b"]))
        _write_split(d, f"Y_{split}.pkl", np.arange(n) % 3)
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"class_names": ["Normal", "DoS", "Probe"], "normal_class": "Normal"}, f)
    _write_split(d, "X_test.pkl", "must not be read")
    _write_split(d, "Y_test.pkl", "must not be read")

    opened = []
    real_open = builtins.open

    def spy(path, *a, **k):
        opened.append(str(path))
        return real_open(path, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    X_tr, y_tr, X_va, y_va, names = load_tuning_data(d)
    assert names == ["DoS", "Probe"]
    assert set(np.unique(y_tr)) == {0, 1} and len(X_va) == len(y_va)
    assert not any("_test" in os.path.basename(p) for p in opened)


def test_grid_configs_distinct_and_deterministic():
    a, b = grid_configs(), grid_configs()
    assert a == b and len(a) == 8
    assert a[0] == _tabnet_params(DEFAULT_CONFIG)
    assert len({json.dumps(c, sort_keys=True) for c in a}) == 8
    assert all(c["n_a"] == c["n_d"] for c in a)


def test_pick_best_first_wins_ties():
    assert pick_best([{"val_macro_f1": 0.5}, {"val_macro_f1": 0.7}, {"val_macro_f1": 0.7}]) == 1


# ---------------------------------------------------------------- selection rules


def _e1(rows):
    return pd.DataFrame(rows, columns=["model", "thr_bin_fnr_mean", "thr_bin_fnr_std", "macro_auc_mean", "pred_ms_per_1k_mean"])


def test_choose_e1_lowest_fnr():
    stats = _e1([["lgbm", 0.02, 0.001, 0.99, 3.0], ["rf", 0.01, 0.001, 0.98, 5.0], ["knn", 0.05, 0.0, 0.99, 1.0]])
    assert choose_e1(stats) == ("rf", ["rf"])


def test_choose_e1_ties_by_auc_then_time_then_name():
    stats = _e1([["lgbm", 0.010, 0.005, 0.99, 3.0], ["rf", 0.012, 0.0, 0.99, 2.0], ["ada", 0.014, 0.0, 0.95, 1.0]])
    winner, ties = choose_e1(stats)
    assert ties == ["ada", "lgbm", "rf"] and winner == "rf"  # equal AUC -> faster
    stats = _e1([["lgbm", 0.0, np.nan, 1.0, 2.0], ["rf", 0.0, np.nan, 1.0, 2.0]])
    assert choose_e1(stats) == ("lgbm", ["lgbm", "rf"])  # NaN std counts as 0; then name


def test_tie_set_is_anchored_on_the_best():
    # a≈b and b≈c but a≉c: only candidates within the best one's std are ties
    stats = pd.DataFrame({"m": ["a", "b", "c"], "x_mean": [0.80, 0.78, 0.76], "x_std": [0.025, 0.025, 0.025]})
    assert tie_set(stats, "x", higher_is_better=True)["m"].tolist() == ["a", "b"]


def test_choose_e2_simpler_option_wins_ties():
    stats = pd.DataFrame({"resample": ["kmeans_smote", "smote", "none"], "macro_f1_mean": [0.70, 0.69, 0.60],
                          "macro_f1_std": [0.02, 0.01, 0.01]})
    assert choose_e2(stats) == ("smote", ["smote", "kmeans_smote"])
    stats.loc[0, "macro_f1_std"] = np.nan
    assert choose_e2(stats) == ("kmeans_smote", ["kmeans_smote"])


def test_choose_p0_uses_given_columns_only():
    stats = pd.DataFrame({"model": ["mlp", "lgbm"], "macro_f1_mean": [0.80, 0.795], "macro_f1_std": [0.01, 0.0],
                          "mcc_mean": [0.70, 0.75]})
    assert choose_p0(stats) == ("lgbm", ["lgbm", "mlp"])


def test_latest_rows_keeps_last_invocation():
    df = pd.DataFrame({"invocation_id": ["20260101-000000", "20260102-000000", "20260101-000000"],
                       "model": ["a", "a", "b"], "seed": [42, 42, 42], "split": ["val"] * 3, "x": [1, 2, 3]})
    out = latest_rows(df, ["model", "seed", "split"])
    assert sorted(out["x"].tolist()) == [2, 3]
