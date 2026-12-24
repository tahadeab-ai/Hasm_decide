"""Unit tests for pure-NumPy evaluation metrics."""

from __future__ import annotations

import pytest

from eval.metrics import (
    accuracy,
    brier_score,
    ece,
    false_acceptance_rate,
    macro_f1,
    nll,
    paired_bootstrap_ci,
    paired_bootstrap_diff_ci,
    risk_coverage,
)


def test_accuracy_and_macro_f1() -> None:
    gold = ["a", "a", "b", "c"]
    pred = ["a", "b", "b", "c"]
    assert accuracy(gold, pred) == pytest.approx(0.75)
    assert 0.0 < macro_f1(gold, pred) < 1.0
    assert macro_f1(["a", "b"], ["a", "b"]) == pytest.approx(1.0)


def test_nll_and_brier_score() -> None:
    gold = ["a", "b"]
    probs = [{"a": 0.9, "b": 0.1}, {"a": 0.2, "b": 0.8}]
    assert nll(gold, probs) > 0.0
    # ((0.9-1)^2 + 0.1^2 + 0.2^2 + (0.8-1)^2) / 2 = (0.02 + 0.08) / 2 = 0.05
    assert brier_score(gold, probs) == pytest.approx(0.05)


def test_ece_zero_for_perfect_calibration() -> None:
    gold = ["a", "b"]
    pred = ["a", "b"]
    probs = [{"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 1.0}]
    assert ece(gold, pred, probs, n_bins=10) == pytest.approx(0.0)


def test_risk_coverage_and_false_acceptance_rate() -> None:
    gold = ["a", "b", "REVIEW", "NO_MATCH"]
    pred = ["a", "a", "REVIEW", "a"]
    abstained = [False, False, True, False]
    is_ood = [False, False, True, True]

    rc = risk_coverage(gold, pred, abstained)
    assert rc["coverage"] == pytest.approx(0.75)
    assert rc["selective_accuracy"] == pytest.approx(1.0 / 3.0)
    assert rc["selective_risk"] == pytest.approx(2.0 / 3.0)
    assert false_acceptance_rate(is_ood, abstained, pred) == pytest.approx(0.5)


def test_paired_bootstrap_ci_is_deterministic() -> None:
    groups = ["g1", "g1", "g2", "g3", "g4"]
    gold = ["a", "a", "b", "a", "b"]
    pred = ["a", "b", "b", "a", "b"]

    ci1 = paired_bootstrap_ci(
        groups,
        lambda idxs: accuracy([gold[i] for i in idxs], [pred[i] for i in idxs]),
        n_resamples=200,
        seed=42,
    )
    ci2 = paired_bootstrap_ci(
        groups,
        lambda idxs: accuracy([gold[i] for i in idxs], [pred[i] for i in idxs]),
        n_resamples=200,
        seed=42,
    )
    assert ci1 == ci2
    assert ci1["low"] <= ci1["point"] <= ci1["high"]


def test_risk_coverage_zero_coverage_returns_none() -> None:
    rc = risk_coverage(["a", "b"], ["REVIEW", "REVIEW"], [True, True])
    assert rc["coverage"] == 0.0
    assert rc["selective_accuracy"] is None
    assert rc["selective_risk"] is None


def test_paired_bootstrap_diff_ci_detects_better_model() -> None:
    cases = [
        {"group_id": "g1", "gold_id": "a"},
        {"group_id": "g1", "gold_id": "b"},
        {"group_id": "g2", "gold_id": "a"},
        {"group_id": "g3", "gold_id": "b"},
    ]
    preds_a = ["a", "b", "a", "b"]  # 1.0 accuracy
    preds_b = ["b", "a", "b", "a"]  # 0.0 accuracy

    def _acc(c_list, p_list) -> float:
        return accuracy([c["gold_id"] for c in c_list], p_list)

    diff_ci = paired_bootstrap_diff_ci(cases, preds_a, preds_b, _acc, n_resamples=200, seed=42)
    assert diff_ci["point"] == pytest.approx(1.0)
    assert diff_ci["low"] == pytest.approx(1.0)
    assert diff_ci["high"] == pytest.approx(1.0)
