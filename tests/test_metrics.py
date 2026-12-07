"""Unit tests for the evaluation metrics, dataset metadata loading and results.csv handling.

No preprocessed data or trained models are needed.
"""

import json
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Framework"))

from All_models import (  # noqa: E402
    append_results_csv,
    confusion_rates,
    evaluate_predictions,
    load_dataset_meta,
)

CLASSES = ["Normal", "DoS", "Probe", "R2L"]
# rows = true class, columns = predicted class
CONFUSION = np.array([
    [90, 6, 3, 1],   # Normal: 100 rows, 10 false alarms
    [4, 40, 5, 1],   # DoS: 50 rows, 4 predicted Normal, 6 predicted as another attack
    [2, 0, 18, 0],   # Probe: 20 rows, 2 predicted Normal
    [6, 0, 0, 4],    # R2L: 10 rows, 6 predicted Normal
])


def from_confusion(confusion):
    """Expand a confusion matrix into (y_true, y_pred) label arrays."""
    y_true, y_pred = [], []
    for t in range(confusion.shape[0]):
        for p in range(confusion.shape[1]):
            y_true += [t] * int(confusion[t, p])
            y_pred += [p] * int(confusion[t, p])
    return np.array(y_true), np.array(y_pred)


def one_hot_proba(y_pred, n_classes):
    return np.eye(n_classes)[y_pred]


def test_per_class_fnr_and_support_by_hand():
    r = confusion_rates(CONFUSION, CLASSES, normal_index=0)
    assert r["Normal_support"] == 100 and r["DoS_support"] == 50
    assert r["Probe_support"] == 20 and r["R2L_support"] == 10
    assert r["Normal_fnr"] == pytest.approx(10 / 100)
    assert r["DoS_fnr"] == pytest.approx(10 / 50)
    assert r["Probe_fnr"] == pytest.approx(2 / 20)
    assert r["R2L_fnr"] == pytest.approx(6 / 10)


def test_binary_view_by_hand():
    r = confusion_rates(CONFUSION, CLASSES, normal_index=0)
    attacks, missed = 80, 4 + 2 + 6
    normals, alarms = 100, 10
    tp, fn, fp = attacks - missed, missed, alarms
    assert r["bin_support_attack"] == attacks and r["bin_support_normal"] == normals
    assert r["bin_fnr"] == pytest.approx(missed / attacks)
    assert r["bin_fpr"] == pytest.approx(alarms / normals)
    assert r["bin_recall"] == pytest.approx(tp / attacks)
    assert r["bin_precision"] == pytest.approx(tp / (tp + fp))
    assert r["bin_f1"] == pytest.approx(2 * tp / (2 * tp + fp + fn))


def test_attack_confused_with_other_attack_is_detected_in_binary_view():
    # DoS rows predicted as Probe/R2L (6 of them) count as per-class misses but not as binary misses.
    r = confusion_rates(CONFUSION, CLASSES, normal_index=0)
    assert r["DoS_fnr"] == pytest.approx(10 / 50)
    dos_only = np.zeros_like(CONFUSION)
    dos_only[1] = [0, 40, 9, 1]
    dos_only[0, 0] = 1
    r2 = confusion_rates(dos_only, CLASSES, normal_index=0)
    assert r2["DoS_fnr"] == pytest.approx(10 / 50)
    assert r2["bin_fnr"] == 0.0


def test_normal_class_not_at_index_zero():
    order = [2, 3, 0, 1]  # new position i holds old class order[i]; Normal moves to index 2
    permuted = CONFUSION[np.ix_(order, order)]
    names = [CLASSES[i] for i in order]
    base = confusion_rates(CONFUSION, CLASSES, normal_index=0)
    r = confusion_rates(permuted, names, normal_index=names.index("Normal"))
    for key in ("bin_fnr", "bin_fpr", "bin_precision", "bin_recall", "bin_f1", "bin_support_attack", "bin_support_normal"):
        assert r[key] == pytest.approx(base[key]), key
    for c in CLASSES:
        assert r[f"{c}_fnr"] == pytest.approx(base[f"{c}_fnr"])


def test_zero_support_class_gives_nan_fnr():
    confusion = CONFUSION.copy()
    confusion[3] = 0  # R2L absent from this split
    r = confusion_rates(confusion, CLASSES, normal_index=0)
    assert r["R2L_support"] == 0
    assert math.isnan(r["R2L_fnr"])
    assert r["bin_fnr"] == pytest.approx(6 / 70)


def test_bin_f1_is_zero_when_no_attack_detected():
    confusion = np.array([[5, 3], [7, 0]])  # every attack predicted normal, 3 false alarms
    r = confusion_rates(confusion, ["Normal", "Attack"], normal_index=0)
    assert r["bin_fnr"] == 1.0
    assert r["bin_f1"] == 0.0
    assert r["bin_precision"] == 0.0


def test_attack_only_data_has_no_binary_keys():
    names = ["DoS", "Probe", "R2L"]
    r = confusion_rates(CONFUSION[1:, 1:], names, normal_index=None)
    assert not any(k.startswith("bin_") for k in r)
    assert r["DoS_fnr"] == pytest.approx(6 / 46)


def test_normal_index_out_of_range_raises():
    with pytest.raises(ValueError):
        confusion_rates(CONFUSION, CLASSES, normal_index=4)


def test_evaluate_predictions_keeps_existing_keys_and_adds_new_ones():
    y_true, y_pred = from_confusion(CONFUSION)
    m = evaluate_predictions(y_true, y_pred, one_hot_proba(y_pred, 4), CLASSES, 0, verbose=False)
    existing = {"accuracy", "macro_f1", "weighted_f1", "mcc", "macro_auc", "confusion_matrix"}
    existing |= {f"{c}_{k}" for c in CLASSES for k in ("acc", "precision", "recall", "f1", "bacc", "mcc")}
    new = {f"{c}_{k}" for c in CLASSES for k in ("fnr", "support")}
    new |= {"bin_fnr", "bin_fpr", "bin_precision", "bin_recall", "bin_f1", "bin_support_attack", "bin_support_normal"}
    assert existing <= set(m)
    assert new <= set(m)
    assert m["confusion_matrix"] == CONFUSION.tolist()
    assert m["R2L_fnr"] == pytest.approx(0.6)


def test_two_class_auc_is_computed():
    y_true = np.array([0, 0, 1, 1, 1])
    proba = np.array([[0.9, 0.1], [0.4, 0.6], [0.35, 0.65], [0.2, 0.8], [0.7, 0.3]])
    m = evaluate_predictions(y_true, proba.argmax(1), proba, ["Normal", "Attack"], 0, verbose=False)
    # positive scores 0.65, 0.8, 0.3 vs negative 0.1, 0.6: 5 of 6 pairs ranked correctly (only 0.3 < 0.6)
    assert m["macro_auc"] == pytest.approx(5 / 6)


def write_meta(tmp_path, meta):
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return str(tmp_path)


def test_load_dataset_meta_uses_normal_class(tmp_path):
    d = write_meta(tmp_path, {"class_names": ["DoS", "Normal", "Probe"], "normal_class": "Normal"})
    assert load_dataset_meta(d) == (["DoS", "Normal", "Probe"], 1)


def test_load_dataset_meta_old_file_with_benign(tmp_path):
    d = write_meta(tmp_path, {"class_names": ["BENIGN", "DoS/DDoS", "PortScan"]})
    assert load_dataset_meta(d) == (["BENIGN", "DoS/DDoS", "PortScan"], 0)


def test_load_dataset_meta_old_file_without_known_name_stops(tmp_path):
    d = write_meta(tmp_path, {"class_names": ["Clean", "DoS"]})
    with pytest.raises(SystemExit):
        load_dataset_meta(d)


def test_load_dataset_meta_unknown_normal_class_stops(tmp_path):
    d = write_meta(tmp_path, {"class_names": ["Normal", "DoS"], "normal_class": "Benign"})
    with pytest.raises(SystemExit):
        load_dataset_meta(d)


def test_append_results_csv_new_and_same_header(tmp_path):
    path = str(tmp_path / "results.csv")
    append_results_csv(path, [{"model": "rf", "macro_f1": 0.5}])
    append_results_csv(path, [{"model": "knn", "macro_f1": 0.6}])
    df = pd.read_csv(path)
    assert df["model"].tolist() == ["rf", "knn"]
    assert df["macro_f1"].tolist() == [0.5, 0.6]


def test_append_results_csv_new_columns_stay_aligned(tmp_path):
    path = str(tmp_path / "results.csv")
    append_results_csv(path, [{"model": "rf", "macro_f1": 0.5}])
    append_results_csv(path, [{"model": "knn", "bin_fnr": 0.1, "macro_f1": 0.6}])
    df = pd.read_csv(path)
    assert df.loc[0, "macro_f1"] == 0.5 and math.isnan(df.loc[0, "bin_fnr"])
    assert df.loc[1, "macro_f1"] == 0.6 and df.loc[1, "bin_fnr"] == 0.1


def test_append_results_csv_empty_file(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text("")
    append_results_csv(str(path), [{"model": "rf", "macro_f1": 0.5}])
    df = pd.read_csv(path)
    assert df["model"].tolist() == ["rf"]
