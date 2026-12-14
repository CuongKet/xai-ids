"""Unit tests for the alert explanation bundle: TreeSHAP additivity and output shapes, LIME statistics from
real rows only, alert selection, report sample, low-confidence flag, feature wording and record fields.

Synthetic data only. LightGBM runs in a subprocess, so it never shares a process with PyTorch.
"""

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pandas as pd
import pytest

FRAMEWORK = os.path.join(os.path.dirname(__file__), "..", "Framework")
sys.path.insert(0, FRAMEWORK)

import alert_explainer as ae  # noqa: E402
from Shap_Lime import _attack_column, lime_explainer, lime_weights  # noqa: E402
from two_stage import compose  # noqa: E402


# ---------------------------------------------------------------- TreeSHAP


def test_attack_column_shapes():
    rng = np.random.default_rng(0)
    pos = rng.normal(size=(4, 3))
    neg = -pos
    v, b = _attack_column(pos, 0.7)
    assert np.allclose(v, pos) and b == 0.7
    v, b = _attack_column(pos, np.array([0.7]))
    assert np.allclose(v, pos) and b == 0.7
    v, b = _attack_column([neg, pos], np.array([-0.7, 0.7]))
    assert np.allclose(v, pos) and b == 0.7
    v, b = _attack_column(np.stack([neg, pos], axis=2), np.array([-0.7, 0.7]))
    assert np.allclose(v, pos) and b == 0.7
    with pytest.raises(ValueError):
        _attack_column([pos, pos, pos], np.zeros(3))


def test_tree_shap_binary_additive_lightgbm():
    code = textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {FRAMEWORK!r})
        import numpy as np, pandas as pd, lightgbm as lgb
        from Shap_Lime import tree_shap_binary
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(400, 6)), columns=[f"f{{i}}" for i in range(6)])
        y = (X["f0"] + 0.5 * X["f1"] ** 2 + rng.normal(scale=0.3, size=400) > 0.5).astype(int)
        m = lgb.LGBMClassifier(n_estimators=30, verbose=-1, random_state=0).fit(X, y)
        v, b, info = tree_shap_binary(m, X.iloc[:50])
        raw = m.predict(X.iloc[:50], raw_score=True)
        assert v.shape == (50, 6), v.shape
        assert np.abs(v.sum(axis=1) + b - raw).max() < 1e-6
        assert info["output"] == "log_odds"
        assert "torch" not in sys.modules
        print("OK")
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and "OK" in r.stdout, r.stderr[-2000:]


# ---------------------------------------------------------------- real rows only


def _lime_ranges(explainer):
    d = explainer.discretizer
    return [(float(d.mins[j][0]), float(d.maxs[j][-1])) for j in sorted(d.mins)]


def _ranges(X):
    return [(float(X[:, j].min()), float(X[:, j].max())) for j in range(X.shape[1])]


def test_lime_statistics_from_given_real_rows_and_cap():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
    expl, n = lime_explainer(X, X.columns, ["n", "a"], seed=3, max_rows=5000)
    assert n == 300
    # LIME's sampling statistics (bin ranges per feature) must come from the real rows given
    assert _lime_ranges(expl) == _ranges(X.to_numpy())

    big = pd.DataFrame(rng.normal(size=(7000, 4)), columns=list("abcd"))
    e1, n1 = lime_explainer(big, big.columns, ["n", "a"], seed=3, max_rows=5000)
    e2, _ = lime_explainer(big, big.columns, ["n", "a"], seed=3, max_rows=5000)
    assert n1 == 5000
    assert _lime_ranges(e1) == _lime_ranges(e2)  # deterministic for a seed
    idx = np.sort(np.random.default_rng(3).choice(7000, size=5000, replace=False))
    assert _lime_ranges(e1) == _ranges(big.to_numpy()[idx])  # only rows of the input


def test_lime_weights_independent_of_order():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 3))
    w = np.array([1.0, -2.0, 0.5])

    def proba(Z):
        p = 1 / (1 + np.exp(-(np.asarray(Z) @ w)))
        return np.column_stack([1 - p, p])

    expl, _ = lime_explainer(X, ["a", "b", "c"], ["n", "a"], seed=0)
    first = lime_weights(expl, X[0], proba, label=1, num_samples=500, seed=0)
    lime_weights(expl, X[1], proba, label=1, num_samples=500, seed=0)
    again = lime_weights(expl, X[0], proba, label=1, num_samples=500, seed=0)
    assert first == again
    assert set(first) == {"a", "b", "c"}


def test_stage2_lime_rows_are_real_attack_rows():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}, index=[10, 11, 12, 13])
    y = np.array([0, 2, 0, 1])
    rows = ae.real_attack_rows(X, y, normal_index=0)
    assert rows.index.tolist() == [11, 13]
    rows = ae.real_attack_rows(X, y, normal_index=2)
    assert rows.index.tolist() == [10, 12, 13]


def test_explainer_never_resamples():
    with open(os.path.join(FRAMEWORK, "alert_explainer.py")) as f:
        src = f.read()
    for name in ("resample_attacks", "resample_with_normal", "prep_utils"):
        assert name not in src


# ---------------------------------------------------------------- selection and sample


def test_select_alerts_matches_compose():
    p = np.array([0.1, 0.5, 0.49999, 0.9, 0.5])
    pos = ae.select_alerts(p, 0.5)
    assert pos.tolist() == [1, 3, 4]
    q = np.tile([0.6, 0.4], (5, 1))
    _, _, flagged, _ = compose(p, q, [1, 2], 3, 0, 0.5)
    assert np.flatnonzero(flagged).tolist() == pos.tolist()


def test_alert_categories():
    y = np.array([0, 1, 3, 1, 3, 2])
    t = np.array([1, 1, 3, 2, 1, 2])
    cats = ae.alert_categories(y, t, normal_index=0, rare_ids=[3])
    assert cats.tolist() == ["false_alarm", "correct", "rare_class", "wrong_type", "rare_class", "correct"]


def test_sample_alerts_deterministic_disjoint_filled():
    cats = np.array(["correct"] * 50 + ["false_alarm"] * 3 + ["wrong_type"] * 10 + ["rare_class"] * 2)
    s1 = ae.sample_alerts(cats, 20, seed=5)
    assert s1 == ae.sample_alerts(cats, 20, seed=5)
    assert len(s1) == 20
    assert all(cats[i] == c for i, c in s1.items())
    counts = pd.Series(list(s1.values())).value_counts()
    assert counts["false_alarm"] == 3 and counts["rare_class"] == 2
    assert counts["correct"] + counts["wrong_type"] == 15
    assert len(ae.sample_alerts(cats[:4], 20, seed=5)) == 4


# ---------------------------------------------------------------- flag


def test_flag_cutoff_rule():
    top = np.linspace(0.5, 1.0, 101)
    assert ae.flag_cutoff(top) == pytest.approx(np.quantile(top, 0.05))
    assert ae.flag_cutoff(top[:19]) is None
    assert ae.apply_flag([0.1, 0.9], None).tolist() == [False, False]
    assert ae.apply_flag([0.5, 0.52, 0.6], 0.525).tolist() == [True, True, False]


def test_evaluate_flag_counts():
    y = np.array([0, 0, 1, 1, 2, 0])
    flag = np.array([True, False, True, False, False, True])
    r = ae.evaluate_flag(flag, y, 0, ["Normal", "DoS", "Probe"])
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 2)
    assert r["precision"] == pytest.approx(2 / 3) and r["recall"] == pytest.approx(2 / 3)
    assert r["flag_rate_true_attacks"] == pytest.approx(1 / 3)
    assert r["flag_rate_per_attack_type"]["DoS"] == {"n": 2, "flagged": 1, "flag_rate": 0.5}
    assert r["flag_rate_per_attack_type"]["Probe"]["flagged"] == 0


# ---------------------------------------------------------------- wording and records


def test_train_percentiles():
    train = np.sort(np.array([[1.0], [2.0], [3.0], [4.0]]), axis=0)
    pct = ae.train_percentiles(train, np.array([[0.0], [2.0], [2.5], [9.0]]))
    assert pct[:, 0].tolist() == [0.0, 0.5, 0.5, 1.0]


def test_onehot_mapping_case_insensitive_and_restricted():
    bases = ["protocol_type", "service", "flag"]
    assert ae.onehot_base("Protocol_type_tcp", bases) == ("protocol_type", "tcp")
    assert ae.onehot_base("service_http", bases) == ("service", "http")
    assert ae.onehot_base("srv_count", bases) is None
    assert ae.onehot_base("dst_host_srv_count", bases) is None
    assert ae.onehot_base("PROTOCOL_MAP_udp", ["PROTOCOL_MAP"]) == ("PROTOCOL_MAP", "udp")


def test_feature_phrase():
    d = {"protocol_type": "protocol", "src_bytes": "bytes sent", "logged_in": "logged in"}
    bases = ["protocol_type"]
    assert ae.feature_phrase("Protocol_type_tcp", 1.2, None, 1.2, d, bases) == "protocol is tcp"
    assert ae.feature_phrase("Protocol_type_tcp", -0.8, None, 1.2, d, bases) == "protocol is not tcp"
    assert ae.feature_phrase("logged_in", 0.9, None, 0.9, d, bases) == "logged in: yes"
    assert ae.feature_phrase("src_bytes", 3.0, 0.95, None, d, bases) == "high bytes sent"
    assert ae.feature_phrase("src_bytes", -1.0, 0.05, None, d, bases) == "low bytes sent"
    assert ae.feature_phrase("src_bytes", 0.0, 0.54, None, d, bases) == "bytes sent (54th percentile)"
    assert ae.feature_phrase("unknown_col", 0.0, 0.95, None, d, bases) == "high unknown_col"
    assert [ae.ordinal(n) for n in (1, 2, 3, 11, 12, 13, 21, 22, 100)] == \
        ["1st", "2nd", "3rd", "11th", "12th", "13th", "21st", "22nd", "100th"]


def test_summary_sentence():
    feats = [(-3.0, "low A"), (2.0, "high B"), (1.0, "service is http"), (0.5, "high C")]
    s = ae.summary_sentence(0.97, feats, "DoS", 0.94, False)
    assert s == "Flagged (P(attack)=0.97) mainly because of high B and service is http; classified as DoS (0.94)."
    s = ae.summary_sentence(0.6, [(-1.0, "low A"), (0.2, "high B")], "Probe", 0.41, True)
    assert "high B and low A" in s and s.endswith("possible false alarm.")


def test_build_record_fields():
    rec = ae.build_record("S42-000001", 1234, 7, {"p_attack": 0.9}, {"predicted_type": "DoS"},
                          {"low_stage2_confidence": False}, "text", "DoS")
    for key in ("alert_id", "row_index", "stage1", "stage2", "confidence_flag", "summary", "evaluation_only"):
        assert key in rec
    assert rec["evaluation_only"] == {"true_label": "DoS"}
    json.dumps(rec)


def test_descriptions_cover_datasets():
    with open(os.path.join(FRAMEWORK, "feature_descriptions.json")) as f:
        table = json.load(f)
    assert set(table) == {"NSL-KDD", "CICIDS-2017", "RoEduNet-SIMARGL2021"}
    assert len(table["NSL-KDD"]["features"]) == 41
    for entry in table.values():
        assert set(entry["categorical"]) <= set(entry["features"])
