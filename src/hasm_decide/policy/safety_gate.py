"""Deterministic 4-tier risk safety gate decoupling judgment from execution."""

from __future__ import annotations

from hasm_decide.contracts import (
    ABSTENTION_IDS,
    CandidateOption,
    PermissionVerdict,
    RiskTier,
)

_RISK_VERDICT_MAP: dict[RiskTier, PermissionVerdict] = {
    RiskTier.READ_ONLY: PermissionVerdict.ALLOW_READ_ONLY,
    RiskTier.REVERSIBLE: PermissionVerdict.ALLOW_DRY_RUN_ONLY,
    RiskTier.MUTATING: PermissionVerdict.REQUIRE_EXPLICIT_APPROVAL,
    RiskTier.DESTRUCTIVE: PermissionVerdict.BLOCK_DESTRUCTIVE,
}


def evaluate_permission(
    selected_id: str,
    abstained: bool,
    candidates: list[CandidateOption],
    state_version_verified: bool = True,
) -> PermissionVerdict:
    """Map a decision and candidate risk tier to an execution permission verdict.

    Hard Rule: confidence/probability is intentionally NOT an input parameter.
    High confidence can never bypass risk tiers.
    """
    if not state_version_verified or abstained or selected_id in ABSTENTION_IDS:
        return PermissionVerdict.ABSTAIN_REVIEW

    candidate_map = {opt.id: opt for opt in candidates}
    candidate = candidate_map.get(selected_id)
    if candidate is None:
        return PermissionVerdict.ABSTAIN_REVIEW

    return _RISK_VERDICT_MAP.get(candidate.risk_tier, PermissionVerdict.ABSTAIN_REVIEW)
