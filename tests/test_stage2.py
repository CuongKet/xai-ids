"""Unit tests for Stage 2: attack resampling, label mapping and the TabNet wrapper.

Synthetic data only. No test here trains LightGBM: LightGBM and PyTorch must not be trained in the same
process on macOS (their OpenMP runtimes can deadlock), and the TabNet tests load PyTorch.
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Framework"))

from prep_utils import resample_attacks  # noqa: E402
from stage2 import attack_subset, label_map  # noqa: E402


def make_data(sizes, n_features=6, seed=0, frame=True):
    """Gaussian blobs, one per class, with the given class sizes; index labels deliberately not 0..n-1."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(loc=3.0 * c, scale=1.0, size=(n, n_features)) for c, n in enumerate(sizes)])
    y = np.concatenate([np.full(n, c) for c, n in enumerate(sizes)])
    X = X.astype(np.float32)
    if frame:
        X = pd.DataFrame(X, columns=[f"f{i}" for i in range(n_features)], index=np.arange(len(y)) * 3 + 7)
    return X, y


def by_class(log):
    return {entry["class"]: entry for entry in log}


@pytest.mark.parametrize("method", ["smote", "kmeans_smote"])
def test_resampling_keeps_originals_first_and_balances(method):
    X, y = make_data([300, 60, 20])
    X_copy, y_copy = X.copy(), y.copy()
    X_out, y_out, syn, log = resample_attacks(X, y, method, seed=1, kmeans_clusters=8)

    pd.testing.assert_frame_equal(X_out.iloc[: len(X)], X)
    np.testing.assert_array_equal(y_out[: len(y)], y)
    assert not syn[: len(y)].any() and syn[len(y):].all()
    assert syn.sum() == len(y_out) - len(y)
    assert np.bincount(y_out).tolist() == [300, 300, 300]
    assert not X_out.index.duplicated().any()
    assert X_out.index[len(X):].min() > X.index.max()
    # inputs untouched
    pd.testing.assert_frame_equal(X, X_copy)
    np.testing.assert_array_equal(y, y_copy)
    entries = by_class(log)
    assert entries[0]["method_used"] == "none" and entries[0]["n_after"] == 300
    assert all(entries[c]["n_after"] == 300 for c in (1, 2))


def test_none_returns_input_unchanged():
    X, y = make_data([50, 10])
    X_out, y_out, syn, log = resample_attacks(X, y, "none", seed=0)
    pd.testing.assert_frame_equal(X_out, X)
    np.testing.assert_array_equal(y_out, y)
    assert not syn.any()
    assert all(e["method_used"] == "none" and e["n_before"] == e["n_after"] for e in log)


def test_same_seed_same_output_and_numpy_input():
    X, y = make_data([200, 40, 15], frame=False)
    a = resample_attacks(X, y, "kmeans_smote", seed=5, kmeans_clusters=8)
    b = resample_attacks(X, y, "kmeans_smote", seed=5, kmeans_clusters=8)
    assert isinstance(a[0], np.ndarray)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])


def test_smote_two_row_class_uses_one_neighbour():
    X, y = make_data([100, 2])
    X_out, y_out, syn, log = resample_attacks(X, y, "smote", seed=0)
    entry = by_class(log)[1]
    assert entry["method_used"] == "smote" and entry["n_after"] == 100
    # with k_neighbors=1 every synthetic row lies on the segment between the two real rows
    a, b = X.to_numpy()[y == 1]
    new = X_out.to_numpy()[syn]
    t = (new - a) @ (b - a) / ((b - a) @ (b - a))
    np.testing.assert_allclose(new, a + np.outer(t, b - a), atol=1e-4)


def test_kmeans_smote_falls_back_to_smote_and_logs_reason():
    X, y = make_data([300, 60, 2])
    _, y_out, _, log = resample_attacks(X, y, "kmeans_smote", seed=0, kmeans_clusters=8)
    entry = by_class(log)[2]
    assert entry["method_used"] == "smote"
    assert entry["fallback_reason"] and "RuntimeError" in entry["fallback_reason"]
    assert by_class(log)[1]["method_used"] == "kmeans_smote"
    assert np.bincount(y_out).tolist() == [300, 300, 300]


@pytest.mark.parametrize("method", ["smote", "kmeans_smote"])
def test_single_row_class_uses_random_oversampling(method):
    X, y = make_data([80, 30, 1])
    X_out, y_out, syn, log = resample_attacks(X, y, method, seed=0, kmeans_clusters=8)
    entry = by_class(log)[2]
    assert entry["method_used"] == "random" and entry["fallback_reason"]
    rows = X_out.to_numpy()[syn & (y_out == 2)]
    assert len(rows) == 79
    np.testing.assert_array_equal(rows, np.repeat(X.to_numpy()[y == 2], 79, axis=0))


def test_unknown_method_raises():
    X, y = make_data([10, 5])
    with pytest.raises(ValueError):
        resample_attacks(X, y, "adasyn", seed=0)


@pytest.mark.parametrize("normal_index", [0, 2])
def test_label_map_and_attack_subset(normal_index):
    names = ["A", "B", "C", "D"]
    names.insert(normal_index, "Normal")
    original_ids, attack_names = label_map(names, normal_index)
    assert normal_index not in original_ids
    assert attack_names == ["A", "B", "C", "D"]
    y = np.array([0, 1, 2, 3, 4, 2, normal_index, 4])
    X = pd.DataFrame({"v": np.arange(len(y))})
    X_att, y_att = attack_subset(X, y, normal_index, original_ids)
    keep = y != normal_index
    assert X_att["v"].tolist() == np.flatnonzero(keep).tolist()
    # round trip back to the original ids
    assert [original_ids[j] for j in y_att] == y[keep].tolist()
    assert all(attack_names[j] == names[o] for j, o in zip(y_att, y[keep]))


def test_label_map_rejects_bad_normal_index():
    with pytest.raises(ValueError):
        label_map(["Normal", "DoS"], 2)


@pytest.fixture(scope="module")
def tabnet_fit():
    pytest.importorskip("pytorch_tabnet")
    from tabnet_model import TabNetModel

    X, y = make_data([150, 100, 50], n_features=5, seed=3)
    Xv, yv = make_data([30, 20, 10], n_features=5, seed=4)
    model = TabNetModel(seed=0, max_epochs=3, patience=3, batch_size=64, virtual_batch_size=32)
    model.fit(X, y, Xv, yv)
    return model, X


def test_tabnet_proba_masks_and_info(tabnet_fit):
    model, X = tabnet_fit
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 3)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(model.predict(X), proba.argmax(axis=1))
    masks = model.explain_masks(X.iloc[:20])
    assert masks.shape == (20, X.shape[1])
    np.testing.assert_allclose(masks.sum(axis=1)[masks.sum(axis=1) > 0], 1.0, atol=1e-6)
    assert {"best_epoch", "best_val_logloss", "epochs_run"} <= set(model.training_info_)


@pytest.mark.parametrize("name", ["model.zip", "model"])
def test_tabnet_save_load_identical(tabnet_fit, tmp_path, name):
    from tabnet_model import TabNetModel

    model, X = tabnet_fit
    zip_path = model.save(tmp_path / name)
    assert zip_path.endswith("model.zip") and os.path.exists(zip_path)
    assert not os.path.exists(str(tmp_path / "model.zip.zip"))
    loaded = TabNetModel.load(tmp_path / name)
    np.testing.assert_array_equal(loaded.predict_proba(X), model.predict_proba(X))
    assert loaded.feature_names_ == list(X.columns)


def test_tabnet_rejects_missing_training_label():
    pytest.importorskip("pytorch_tabnet")
    from tabnet_model import TabNetModel

    X, y = make_data([20, 20, 20], n_features=4)
    y = np.where(y == 1, 2, y)  # label 1 missing
    with pytest.raises(ValueError):
        TabNetModel(max_epochs=1).fit(X, y, X, y)
