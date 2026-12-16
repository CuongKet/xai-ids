"""Unit tests for the realistic noise variant of the stability test and the per-column flip diagnostic.

Synthetic data only; no LightGBM or PyTorch model is used.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import MaxAbsScaler, StandardScaler

FRAMEWORK = os.path.join(os.path.dirname(__file__), "..", "Framework")
sys.path.insert(0, FRAMEWORK)

import xai_metrics as xm  # noqa: E402


def _raw_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "duration": rng.exponential(50.0, n),                     # continuous
        "bytes": rng.integers(0, 100_000, n).astype(float),       # integer, many values
        "tos": rng.choice([0, 8, 16, 32, 184], n).astype(float),  # integer, few values -> code
        "port": rng.integers(0, 65_536, n).astype(float),         # integer, many values, identifier
        "flag": rng.integers(0, 2, n).astype(float),              # binary -> fixed
    })


def _model_space(raw, scaler, dtype=np.float64):
    scaler.fit(raw)
    return pd.DataFrame(scaler.transform(raw).astype(dtype), columns=raw.columns), scaler


def _classes(X, scaler, ident=("port",)):
    raw = pd.DataFrame(scaler.inverse_transform(X.to_numpy(dtype=np.float64)), columns=X.columns)
    return xm.column_classes(X, raw, ident)


def test_std_variant_is_the_previous_perturbation():
    raw = _raw_frame()
    X, _ = _model_space(raw, StandardScaler())
    sample = {"settings": {}}  # no "noise" key: runs written before the option existed
    fn = xm.stage_perturber(sample, "stage1", X, data_dir="unused")
    std, fixed = X.to_numpy().std(axis=0), xm.fixed_columns(X.to_numpy())
    row = X.to_numpy()[3]
    for seed in (1, 7, 12345):
        assert np.array_equal(fn(row, seed), xm.perturb(row, std, fixed, seed))
    assert np.array_equal(xm.stage_perturber({"noise": {"kind": "std"}}, "stage1", X, "unused")(row, 5),
                          xm.perturb(row, std, fixed, 5))


@pytest.mark.parametrize("scaler,dtype", [(StandardScaler(), np.float64), (MaxAbsScaler(), np.float32)])
def test_column_classes(scaler, dtype):
    raw = _raw_frame()
    X, sc = _model_space(raw, scaler, dtype)
    classes = _classes(X, sc)
    assert classes == {"duration": "continuous", "bytes": "integer", "tos": "code", "port": "code", "flag": "fixed"}
    # without the identifier list the port is an ordinary integer field
    assert _classes(X, sc, ident=())["port"] == "integer"


def test_is_integer_valued_tolerates_float32_rounding():
    v = np.array([0, 1, 29200, 65535, 8192], dtype=np.float64)
    z = (v / 65535.0).astype(np.float32).astype(np.float64) * 65535.0
    assert not np.array_equal(z, v) and xm.is_integer_valued(z)
    assert not xm.is_integer_valued([0.0, 0.5, 2.0])


@pytest.mark.parametrize("scaler,dtype", [(StandardScaler(), np.float64), (MaxAbsScaler(), np.float32)])
def test_realistic_noise_keeps_values_plausible(scaler, dtype):
    raw = _raw_frame()
    X, sc = _model_space(raw, scaler, dtype)
    classes = _classes(X, sc)
    cols = list(X.columns)
    offset, slope = xm.scaler_affine(sc, cols)
    noise = xm.RealisticNoise(classes, X, offset, slope, cols, share=0.5)  # large noise to reach the bounds
    Xa = X.to_numpy(dtype=np.float64)
    lo_raw, hi_raw = raw.min().to_numpy(), raw.max().to_numpy()
    changed = {c: 0 for c in cols}
    for i in range(50):
        row = Xa[i]
        z = noise(row, seed=100 + i)
        zr = sc.inverse_transform(z[None, :])[0]
        for j, c in enumerate(cols):
            changed[c] += int(z[j] != row[j])
            if classes[c] in ("fixed", "code"):
                assert z[j] == row[j]
            elif classes[c] == "integer":
                assert abs(zr[j] - round(zr[j])) < 1e-6 * max(1.0, abs(zr[j]))
                assert lo_raw[j] - 1e-6 <= round(zr[j]) <= hi_raw[j] + 1e-6
            else:
                assert Xa[:, j].min() - 1e-12 <= z[j] <= Xa[:, j].max() + 1e-12
    assert changed["bytes"] > 0 and changed["duration"] > 0
    assert changed["tos"] == changed["port"] == changed["flag"] == 0


def test_realistic_noise_uses_the_same_draws_as_std():
    raw = _raw_frame()
    X, sc = _model_space(raw, StandardScaler())
    classes = {c: "continuous" for c in X.columns}
    classes["flag"] = "fixed"
    offset, slope = xm.scaler_affine(sc, list(X.columns))
    noise = xm.RealisticNoise(classes, X, offset, slope, list(X.columns))
    row = X.to_numpy()[10]
    expected = xm.perturb(row, X.to_numpy().std(axis=0), xm.fixed_columns(X.to_numpy()), 42)
    lo, hi = X.to_numpy().min(axis=0), X.to_numpy().max(axis=0)
    assert np.allclose(noise(row, 42), np.clip(expected, np.minimum(lo, row), np.maximum(hi, row)))


def test_original_value_outside_training_range_is_not_moved_by_clipping():
    raw = _raw_frame()
    X, sc = _model_space(raw, StandardScaler())
    classes = _classes(X, sc)
    cols = list(X.columns)
    offset, slope = xm.scaler_affine(sc, cols)
    noise = xm.RealisticNoise(classes, X, offset, slope, cols, share=0.0)
    row = X.to_numpy()[0].copy()
    row[cols.index("duration")] = X["duration"].max() + 5.0  # test row beyond the training maximum
    assert np.allclose(noise(row, 1), row)


def test_identifier_fields_and_missing_preprocessor(tmp_path):
    path = tmp_path / "fields.json"
    path.write_text(json.dumps({"D": ["port"], "E": ["other"]}))
    assert xm.identifier_fields("D", ["port", "tos"], path=str(path)) == ["port"]
    assert xm.identifier_fields("F", ["port"], path=str(path)) == []
    with pytest.raises(SystemExit, match="not columns"):
        xm.identifier_fields("D", ["tos"], path=str(path))
    with pytest.raises(SystemExit, match="preprocessor.joblib"):
        xm.load_preprocessor(str(tmp_path))
    with open(xm.NOISE_FIELDS_FILE) as f:
        assert "CICIDS-2017" in json.load(f)


def test_perturbed_columns():
    raw = _raw_frame()
    X, sc = _model_space(raw, StandardScaler())
    cols = list(X.columns)
    assert xm.perturbed_columns({}, "stage1", cols, X) == ["duration", "bytes", "tos", "port"]
    sample = {"noise": {"kind": "realistic", "classes": {"stage1": _classes(X, sc)}}}
    assert xm.perturbed_columns(sample, "stage1", cols, X) == ["duration", "bytes"]


def test_flip_by_column_counts():
    # toy model: alert while column 0 < 1 (column 1 is ignored)
    proba = lambda Z: (np.asarray(Z)[:, 0] < 1.0).astype(float)  # noqa: E731
    X_rows = np.array([[0.0, 0.0], [0.5, 0.0]])
    copies = np.array([[[2.0, 9.0], [0.0, 9.0]],     # copy 1 crosses on column 0
                       [[0.5, 9.0], [3.0, 0.0]]])    # copy 2 crosses on column 0
    df = xm.flip_by_column(X_rows, copies, proba, 0.5, ["a", "b"], ["a", "b"])
    got = dict(zip(df["column"], df["flip_share"]))
    assert got == {"(all columns)": 0.5, "a": 0.5, "b": 0.0}
    md = "\n".join(xm.flip_markdown(df.assign(**{"class": "x", "flip_share_mean": df["flip_share"],
                                                  "flip_share_std": 0.0})))
    assert md.index("(all columns)") < md.index("| a |")


def test_noise_notes():
    assert "std" in xm.noise_notes({"kind": "std"})[0]
    notes = xm.noise_notes({"kind": "realistic", "code_max_distinct": 256, "identifier_fields": ["port"],
                            "classes": {"stage1": {"a": "fixed", "port": "code", "b": "integer"}}})
    text = "\n".join(notes)
    assert "code (1): port" in text and "integer (1): b" in text and "fixed (1)" in text


def test_stage_classes_follow_all_training_rows():
    raw = _raw_frame()
    # rows of a subset in which "bytes" takes few values and "duration" takes only two
    sub = raw.iloc[:40].copy()
    sub["bytes"] = np.tile([10.0, 20.0, 30.0, 40.0], 10)
    sub["duration"] = np.tile([1.5, 2.5], 20)
    X, scaler = _model_space(raw, StandardScaler())
    X_sub = pd.DataFrame(scaler.transform(sub), columns=sub.columns)
    all_classes = _classes(X, scaler)
    assert all_classes["bytes"] == "integer"
    assert _classes(X_sub, scaler)["bytes"] == "code"  # what a per-subset rule would give
    got = xm.stage_classes(all_classes, X_sub)
    assert got["bytes"] == "integer"
    assert got["duration"] == "fixed"  # two values in the subset: unchanged, as in the std variant
    assert got["tos"] == all_classes["tos"] == "code"
    assert got["port"] == "code" and got["flag"] == "fixed"
    assert xm.stage_classes(all_classes, X) == all_classes
