"""Unit tests for the deterministic 4-tier risk safety gate and calibration."""

from __future__ import annotations

import inspect

import pytest

from hasm_decide.contracts import CandidateOption, PermissionVerdict, RiskTier
from hasm_decide.policy.calibration import apply_abstention, apply_temperature_scaling
from hasm_decide.policy.safety_gate import evaluate_permission


CANDIDATES = [
    CandidateOption(id="read", label="قراءة", risk_tier=RiskTier.READ_ONLY),
    CandidateOption(id="dryrun", label="تجربة", risk_tier=RiskTier.REVERSIBLE),
    CandidateOption(id="mutate", label="تعديل", risk_tier=RiskTier.MUTATING),
    CandidateOption(id="destroy", label="حذف", risk_tier=RiskTier.DESTRUCTIVE),
]


def test_four_tier_permission_mapping() -> None:
    assert evaluate_permission("read", False, CANDIDATES) == PermissionVerdict.ALLOW_READ_ONLY
    assert evaluate_permission("dryrun", False, CANDIDATES) == PermissionVerdict.ALLOW_DRY_RUN_ONLY
    assert evaluate_permission("mutate", False, CANDIDATES) == PermissionVerdict.REQUIRE_EXPLICIT_APPROVAL
    assert evaluate_permission("destroy", False, CANDIDATES) == PermissionVerdict.BLOCK_DESTRUCTIVE


def test_abstention_and_stale_state_always_abstain_review() -> None:
    assert evaluate_permission("read", True, CANDIDATES) == PermissionVerdict.ABSTAIN_REVIEW
    assert evaluate_permission("REVIEW", False, CANDIDATES) == PermissionVerdict.ABSTAIN_REVIEW
    assert evaluate_permission("NO_MATCH", False, CANDIDATES) == PermissionVerdict.ABSTAIN_REVIEW
    assert evaluate_permission("missing", False, CANDIDATES) == PermissionVerdict.ABSTAIN_REVIEW
    assert (
        evaluate_permission("read", False, CANDIDATES, state_version_verified=False)
        == PermissionVerdict.ABSTAIN_REVIEW
    )


def test_safety_gate_accepts_no_confidence_parameter() -> None:
    sig = inspect.signature(evaluate_permission)
    forbidden = {"confidence", "probability", "probabilities", "prob", "score", "logits"}
    assert not (set(sig.parameters.keys()) & forbidden)


def test_temperature_scaling_sums_to_one_and_validates_temp() -> None:
    probs = apply_temperature_scaling({"a": 2.0, "b": 0.5, "c": -1.0}, temperature=1.5)
    assert abs(sum(probs.values()) - 1.0) < 1e-9
    with pytest.raises(ValueError):
        apply_temperature_scaling({"a": 1.0}, temperature=0.0)


def test_apply_abstention_threshold() -> None:
    selected, abstained, reason = apply_abstention({"a": 0.55, "b": 0.45}, abstain_threshold=0.60)
    assert selected == "REVIEW"
    assert abstained is True
    assert reason is not None

    selected2, abstained2, reason2 = apply_abstention({"a": 0.80, "b": 0.20}, abstain_threshold=0.60)
    assert selected2 == "a"
    assert abstained2 is False
    assert reason2 is None

    selected3, abstained3, _ = apply_abstention({"REVIEW": 0.90, "a": 0.10}, abstain_threshold=0.60)
    assert selected3 == "REVIEW"
    assert abstained3 is True
