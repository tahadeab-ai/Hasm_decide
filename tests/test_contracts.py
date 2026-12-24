"""Unit tests for strict Pydantic v2 contracts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from hasm_decide.contracts import (
    CandidateOption,
    DecisionCase,
    DecisionResponse,
    PermissionVerdict,
    RiskTier,
    SplitType,
    StatePayload,
    TimingMs,
    compute_state_version,
)


def _sample_case(**overrides) -> dict:
    base = {
        "case_id": "t-001",
        "group_id": "g-001",
        "split": SplitType.test,
        "domain": "mcp_routing",
        "language": "ar",
        "dialect": "msa",
        "source": "unit_test",
        "license": "Apache-2.0",
        "state": StatePayload(
            state_version=compute_state_version("بحث ٢٠٢٦", "بحث 2026"),
            raw_text="بحث ٢٠٢٦",
            normalized_text="بحث 2026",
        ),
        "criterion": "اختر الأداة المناسبة",
        "candidates": [
            CandidateOption(id="a", label="خيار أ", risk_tier=RiskTier.READ_ONLY),
            CandidateOption(id="b", label="خيار ب", risk_tier=RiskTier.MUTATING),
        ],
        "gold_id": "a",
        "is_ood": False,
    }
    base.update(overrides)
    return base


def test_valid_decision_case_preserves_arabic_digits() -> None:
    case = DecisionCase(**_sample_case(tags=["arabic_digits", "opt_2"]))
    assert "٢٠٢٦" in case.state.raw_text
    assert "2026" in case.state.normalized_text
    assert case.tags == ["arabic_digits", "opt_2"]


def test_extra_fields_forbidden() -> None:
    with pytest.raises(ValidationError):
        DecisionCase(**_sample_case(unexpected_field=True))


def test_duplicate_candidate_ids_rejected() -> None:
    with pytest.raises(ValidationError):
        DecisionCase(
            **_sample_case(
                candidates=[
                    CandidateOption(id="dup", label="1"),
                    CandidateOption(id="dup", label="2"),
                ],
                gold_id="dup",
            )
        )


def test_min_two_candidates_required() -> None:
    with pytest.raises(ValidationError):
        DecisionCase(
            **_sample_case(
                candidates=[CandidateOption(id="only", label="1")],
                gold_id="only",
            )
        )


def test_invalid_gold_id_rejected() -> None:
    with pytest.raises(ValidationError):
        DecisionCase(**_sample_case(gold_id="non_existent"))


def test_abstention_gold_id_allowed() -> None:
    case_review = DecisionCase(**_sample_case(gold_id="REVIEW", is_ood=True))
    case_nomatch = DecisionCase(**_sample_case(gold_id="NO_MATCH", is_ood=True))
    assert case_review.gold_id == "REVIEW"
    assert case_nomatch.gold_id == "NO_MATCH"


def test_decision_response_rejects_hallucinated_selected_id() -> None:
    with pytest.raises(ValidationError):
        DecisionResponse(
            case_id="t-001",
            state_version="sha256:abc",
            selected_id="invented_id",
            abstained=False,
            probabilities={"a": 0.7, "b": 0.3},
            permission_verdict=PermissionVerdict.ALLOW_READ_ONLY,
            pack_used="test",
            timing_ms=TimingMs(preprocess=0.1, inference=0.2),
        )


def test_decision_response_rejects_bad_probability_sum() -> None:
    with pytest.raises(ValidationError):
        DecisionResponse(
            case_id="t-001",
            state_version="sha256:abc",
            selected_id="a",
            abstained=False,
            probabilities={"a": 0.7, "b": 0.5},
            permission_verdict=PermissionVerdict.ALLOW_READ_ONLY,
            pack_used="test",
            timing_ms=TimingMs(preprocess=0.1, inference=0.2),
        )
