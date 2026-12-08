"""Unit tests for the two-stage runner: threshold choice, composition, error breakdown, step runner.

Synthetic data only; no model is trained here.
"""

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Framework"))

from stage2 import stage2_labels  # noqa: E402
from two_stage import binary_rates, compose, error_breakdown, run_steps, select_threshold  # noqa: E402

# 3 normal rows (0) and 2 attack rows (1); the highest score belongs to a normal row
Y_MIXED = np.array([0, 0, 1, 1, 0])
P_MIXED = np.array([0.9, 0.1, 0.8, 0.7, 0.2])


def test_threshold_smallest_within_budget():
    r = select_threshold(Y_MIXED, P_MIXED, max_fpr=0.34)
    assert r["rule"] == "min_threshold_within_max_fpr"
    assert r["threshold"] == pytest.approx(0.7)
    assert r["val_fpr"] == pytest.approx(1 / 3) and r["val_fnr"] == 0.0
    assert binary_rates(Y_MIXED, P_MIXED, r["threshold"]) == pytest.approx((0.0, 1 / 3))


def test_threshold_fallback_when_budget_cannot_be_met():
    r = select_threshold(Y_MIXED, P_MIXED, max_fpr=0.0)
    assert r["rule"] == "fallback_min_fpr"
    assert math.isfinite(r["threshold"])
    assert r["threshold"] == pytest.approx(0.7)
    assert r["val_fpr"] == pytest.approx(1 / 3)


def test_threshold_full_budget_flags_everything():
    r = select_threshold(Y_MIXED, P_MIXED, max_fpr=1.0)
    assert r["threshold"] == pytest.approx(P_MIXED.min())
    assert r["val_fnr"] == 0.0


def test_threshold_separable_scores():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    r = select_threshold(y, p, max_fpr=0.0)
    assert r["rule"] == "min_threshold_within_max_fpr"
    assert r["threshold"] == pytest.approx(0.8)
    assert r["val_fnr"] == 0.0 and r["val_fpr"] == 0.0


def test_threshold_respects_budget_on_random_scores():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(0.3 * y + rng.normal(0.35, 0.2, 500), 0, 1)
    for max_fpr in (0.0, 0.01, 0.05, 0.2):
        r = select_threshold(y, p, max_fpr)
        assert math.isfinite(r["threshold"])
        fnr, fpr = binary_rates(y, p, r["threshold"])
        assert fpr == pytest.approx(r["val_fpr"]) and fnr == pytest.approx(r["val_fnr"])
        if r["rule"] == "min_threshold_within_max_fpr":
            assert fpr <= max_fpr
            # any smaller candidate threshold would exceed the budget
            smaller = np.unique(p[p < r["threshold"]])
            if len(smaller):
                assert binary_rates(y, p, smaller.max())[1] > max_fpr


def test_threshold_needs_both_classes():
    with pytest.raises(ValueError):
        select_threshold(np.zeros(4), np.linspace(0, 1, 4), 0.01)


@pytest.mark.parametrize(
    "class_names, normal_index, original_ids, expected_pred",
    [
        (["Normal", "DoS", "Probe"], 0, [1, 2], [0, 2, 1, 1]),
        (["DoS", "Probe", "Normal"], 2, [0, 1], [2, 1, 0, 0]),
    ],
)
def test_compose(class_names, normal_index, original_ids, expected_pred):
    p = np.array([0.2, 0.6, 0.9, 0.5])
    q = np.array([[0.7, 0.3], [0.4, 0.6], [0.9, 0.1], [0.5, 0.5]])
    pred, proba, flagged, stage2_type = compose(p, q, original_ids, 3, normal_index, threshold=0.5)
    assert pred.tolist() == expected_pred  # p == threshold counts as flagged; ties in q go to the first type
    assert flagged.tolist() == [False, True, True, True]
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    np.testing.assert_allclose(proba[:, normal_index], 1 - p)
    np.testing.assert_allclose(proba[0, original_ids], 0.2 * q[0])
    assert stage2_type.tolist() == [original_ids[i] for i in q.argmax(axis=1)]


def test_compose_rejects_bad_stage2_probabilities():
    with pytest.raises(ValueError):
        compose(np.array([0.5]), np.array([[0.5, 0.2]]), [1, 2], 3, 0, 0.5)
    with pytest.raises(ValueError):
        compose(np.array([0.5, 0.5]), np.array([[0.5, 0.5]]), [1, 2], 3, 0, 0.5)


def test_error_breakdown_by_hand():
    names = ["Normal", "A", "B"]
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    flagged = np.array([0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1], dtype=bool)
    stage2_type = np.array([1, 1, 1, 2, 2, 1, 2, 1, 1, 2, 2, 1])
    bd = error_breakdown(y, flagged, stage2_type, names, normal_index=0)
    a, b = bd["attack_classes"]["A"], bd["attack_classes"]["B"]
    assert (a["n"], a["missed_by_stage1"], a["wrong_type"], a["correct"]) == (4, 1, 1, 2)
    assert (b["n"], b["missed_by_stage1"], b["wrong_type"], b["correct"]) == (3, 1, 1, 1)
    assert a["missed_rate"] == pytest.approx(0.25)
    assert bd["normal"]["n"] == 5 and bd["normal"]["false_alarms"] == 2
    assert bd["normal"]["false_alarm_rate"] == pytest.approx(0.4)
    assert bd["normal"]["false_alarm_types"] == {"A": 1, "B": 1}
    assert bd["totals"] == {
        "alerts": 7, "true_alerts": 5, "false_alerts": 2, "attacks_missed": 2, "attacks_wrong_type": 2,
    }
    assert "Normal" not in bd["attack_classes"]


def test_run_steps_stops_at_first_failure(tmp_path):
    marker = tmp_path / "later_step_ran"
    py = sys.executable
    steps = [
        ("ok", [py, "-c", "print('fine')"], str(tmp_path / "ok.log")),
        ("broken", [py, "-c", "import sys; print('boom'); sys.exit(3)"], str(tmp_path / "broken.log")),
        ("later", [py, "-c", f"open({str(marker)!r}, 'w').close()"], str(tmp_path / "later.log")),
    ]
    name, code, tail = run_steps(steps)
    assert (name, code) == ("broken", 3)
    assert "boom" in tail
    assert not marker.exists()
    assert run_steps(steps[:1]) is None


def test_stage2_labels_modes():
    names = ["DoS", "Normal", "Probe"]
    assert stage2_labels(names, 1, all_classes=True) == ([0, 1, 2], names, 1)
    assert stage2_labels(names, 1, all_classes=False) == ([0, 2], ["DoS", "Probe"], None)
