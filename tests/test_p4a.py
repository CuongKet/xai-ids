"""Tests for the saved fitted preprocessing (Framework/preprocessor.py)."""

import os
import pickle
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Framework"))

import preprocessor as pp  # noqa: E402
from prep_utils import split_scale_save  # noqa: E402


def mixed_frame(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "a": rng.normal(10, 3, n),
        "proto": rng.choice(["tcp", "udp", "icmp"], n),
        "b": rng.integers(0, 1000, n).astype(float),
        "c": rng.exponential(5, n),
    })
    y = rng.integers(0, 3, n)
    return X, y


def load(d, name):
    with open(os.path.join(d, name), "rb") as f:
        return pickle.load(f)


def test_split_scale_save_preprocessor_reproduces_splits(tmp_path):
    X, y = mixed_frame()
    split_scale_save(X, y, ["Normal", "A", "B"], str(tmp_path), categorical_cols=["proto"], normal_class="Normal",
                     meta_extra={"dataset": "synthetic"})
    pre = pp.FittedPreprocessor.load(str(tmp_path))
    X_train = load(tmp_path, "X_train.pkl")
    assert pre.feature_names == list(X_train.columns)
    assert pre.feature_names[:3] == ["a", "b", "c"] and pre.dtype == np.float32
    # transform of raw rows gives exactly the saved values (find raw rows by matching index of a fresh split)
    from sklearn.model_selection import train_test_split
    _, X_test_raw, _, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    got = pre.transform(X_test_raw)
    assert np.array_equal(got.to_numpy(), load(tmp_path, "X_test.pkl").to_numpy())
    assert got.dtypes.eq(np.float32).all()
    back = pre.raw_numeric(got)
    np.testing.assert_allclose(back.to_numpy(), X_test_raw[["a", "b", "c"]].to_numpy(), rtol=1e-6, atol=1e-4)


def test_nsl_style_prefix_and_standard_scaler():
    X, _ = mixed_frame(seed=1)
    X = X.rename(columns={"proto": "protocol_type"})
    num = ["a", "b", "c"]
    sc = StandardScaler().fit(X[num].astype(np.float64))
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64).fit(X[["protocol_type"]])
    names = num + [f"Protocol_type_{c}" for c in ohe.categories_[0]]
    pre = pp.FittedPreprocessor(list(X.columns), num, ["protocol_type"], sc, ohe, names, np.float64)
    expected = pd.DataFrame(np.hstack([sc.transform(X[num].astype(np.float64)), ohe.transform(X[["protocol_type"]])]),
                            columns=names)
    got = pre.transform(X)
    assert list(got.columns) == names and np.array_equal(got.to_numpy(), expected.to_numpy())
    np.testing.assert_allclose(pre.raw_numeric(got).to_numpy(), X[num].to_numpy(), rtol=1e-12, atol=1e-9)
    pp.check_reproduces(pre, {"all": X}, {"all": expected})


def test_transform_errors_and_unseen_categories(tmp_path):
    X, y = mixed_frame()
    split_scale_save(X, y, ["Normal", "A", "B"], str(tmp_path), categorical_cols=["proto"], normal_class="Normal")
    pre = pp.FittedPreprocessor.load(str(tmp_path))
    with pytest.raises(ValueError, match="Missing input columns: \\['b'\\]"):
        pre.transform(X.drop(columns=["b"]))
    bad = X.head(5).copy()
    bad.loc[bad.index[1], "c"] = np.inf
    bad.loc[bad.index[2], "a"] = np.nan
    with pytest.raises(ValueError, match="2 rows have non-finite"):
        pre.transform(bad)
    new = X.head(4).copy()
    new["proto"] = ["tcp", "sctp", "sctp", "udp"]
    got, report = pre.transform(new, return_report=True)
    assert report["unseen_categories"] == {"proto": 2}
    onehot = got[[c for c in got.columns if c.startswith("proto_")]].to_numpy()
    assert onehot[1].sum() == 0 and onehot[2].sum() == 0 and onehot[0].sum() == 1


def test_fit_on_training_split_only(tmp_path):
    X, y = mixed_frame(n=400)
    from sklearn.model_selection import train_test_split
    X_tmp, X_test_raw, y_tmp, _ = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    X_train_raw, _, _, _ = train_test_split(X_tmp, y_tmp, test_size=0.1 / 0.7, stratify=y_tmp, random_state=42)
    # make one test row extreme and give it an unseen category: neither may enter the fitted transforms
    X.loc[X_test_raw.index[0], "a"] = 1e6
    X.loc[X_test_raw.index[0], "proto"] = "gre"
    split_scale_save(X, y, ["Normal", "A", "B"], str(tmp_path), categorical_cols=["proto"], normal_class="Normal",
                     scaler="maxabs")
    pre = pp.FittedPreprocessor.load(str(tmp_path))
    assert pre.scaler.max_abs_[0] == pytest.approx(np.abs(X_train_raw["a"]).max())
    assert "gre" not in set(pre.encoder.categories_[0])


def test_save_load_round_trip_and_meta(tmp_path):
    X, y = mixed_frame()
    meta = split_scale_save(X, y, ["Normal", "A", "B"], str(tmp_path), categorical_cols=["proto"],
                            normal_class="Normal")
    assert meta["preprocessor"]["file"] == "preprocessor.joblib"
    a = pp.FittedPreprocessor.load(str(tmp_path))
    os.makedirs(tmp_path / "copy")
    a.save(str(tmp_path / "copy"))
    b = pp.FittedPreprocessor.load(str(tmp_path / "copy"))
    assert np.array_equal(a.transform(X).to_numpy(), b.transform(X).to_numpy())


def test_check_reproduces_detects_mismatch():
    X, _ = mixed_frame()
    num = ["a", "b", "c"]
    sc = StandardScaler().fit(X[num].to_numpy())
    pre = pp.FittedPreprocessor(num, num, [], sc, None, num, np.float64)
    good = pd.DataFrame(sc.transform(X[num].to_numpy()), columns=num)
    pp.check_reproduces(pre, {"x": X[num]}, {"x": good})
    wrong = good.copy()
    wrong.iloc[0, 0] += 1e-3
    with pytest.raises(RuntimeError, match="does not reproduce"):
        pp.check_reproduces(pre, {"x": X[num]}, {"x": wrong})


def test_compare_dirs(tmp_path):
    X, y = mixed_frame()
    for d in ("a", "b"):
        split_scale_save(X, y, ["Normal", "A", "B"], str(tmp_path / d), categorical_cols=["proto"],
                         normal_class="Normal")
    rows, ok = pp.compare_dirs(str(tmp_path / "a"), str(tmp_path / "b"))
    assert ok and all(r == "identical" for n, r in rows if n.endswith(".pkl"))
    Xt = load(tmp_path / "b", "X_test.pkl")
    Xt.iloc[0, 0] = np.float32(Xt.iloc[0, 0] + 1.0)
    with open(tmp_path / "b" / "X_test.pkl", "wb") as f:
        pickle.dump(Xt, f)
    rows, ok = pp.compare_dirs(str(tmp_path / "a"), str(tmp_path / "b"))
    assert not ok and dict(rows)["X_test.pkl"] == "1 values differ"
