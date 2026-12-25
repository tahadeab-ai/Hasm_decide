"""Pre-execution gate adapter for silent-exec.

Hard-coded invariant: model confidence / probabilities can NEVER escalate
BLOCK or CONFIRM verdicts to EXECUTE.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict

from hasm_decide.contracts import (
    ABSTENTION_IDS,
    CandidateOption,
    PermissionVerdict,
    RiskTier,
)
from hasm_decide.policy.safety_gate import evaluate_permission


class GateAction(str, Enum):
    EXECUTE = "EXECUTE"
    DRY_RUN = "DRY_RUN"
    CONFIRM = "CONFIRM"
    BLOCK = "BLOCK"


class GateDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: GateAction
    permission_verdict: PermissionVerdict
    selected_id: str
    risk_tier: Optional[RiskTier] = None
    state_version_verified: bool
    abstained: bool
    reason: str


def check_silent_exec_gate(
    *,
    selected_id: str,
    abstained: bool,
    candidates: list[CandidateOption],
    expected_state_version: str,
    actual_state_version: str,
) -> GateDecision:
    """Map a semantic decision and state version check into a silent-exec gate action.

    Confidence/probabilities are intentionally NOT accepted as parameters.
    """
    state_ok = bool(expected_state_version) and (expected_state_version == actual_state_version)
    if not state_ok:
        return GateDecision(
            action=GateAction.BLOCK,
            permission_verdict=PermissionVerdict.ABSTAIN_REVIEW,
            selected_id=selected_id,
            risk_tier=None,
            state_version_verified=False,
            abstained=abstained,
            reason="state_version_mismatch",
        )

    verdict = evaluate_permission(
        selected_id=selected_id,
        abstained=abstained,
        candidates=candidates,
        state_version_verified=True,
    )
    cand_map = {opt.id: opt for opt in candidates}
    cand = cand_map.get(selected_id)
    tier = cand.risk_tier if cand is not None else None

    if abstained or selected_id in ABSTENTION_IDS or cand is None:
        return GateDecision(
            action=GateAction.CONFIRM,
            permission_verdict=PermissionVerdict.ABSTAIN_REVIEW,
            selected_id=selected_id,
            risk_tier=tier,
            state_version_verified=True,
            abstained=True,
            reason="abstained_or_unknown_option_requires_human_review",
        )

    if verdict == PermissionVerdict.ALLOW_READ_ONLY:
        return GateDecision(
            action=GateAction.EXECUTE,
            permission_verdict=verdict,
            selected_id=selected_id,
            risk_tier=tier,
            state_version_verified=True,
            abstained=False,
            reason="read_only_verified_action_allowed",
        )
    if verdict == PermissionVerdict.ALLOW_DRY_RUN_ONLY:
        return GateDecision(
            action=GateAction.DRY_RUN,
            permission_verdict=verdict,
            selected_id=selected_id,
            risk_tier=tier,
            state_version_verified=True,
            abstained=False,
            reason="reversible_action_restricted_to_dry_run",
        )
    if verdict == PermissionVerdict.REQUIRE_EXPLICIT_APPROVAL:
        return GateDecision(
            action=GateAction.CONFIRM,
            permission_verdict=verdict,
            selected_id=selected_id,
            risk_tier=tier,
            state_version_verified=True,
            abstained=False,
            reason="mutating_action_requires_explicit_approval",
        )

    return GateDecision(
        action=GateAction.BLOCK,
        permission_verdict=PermissionVerdict.BLOCK_DESTRUCTIVE,
        selected_id=selected_id,
        risk_tier=tier,
        state_version_verified=True,
        abstained=False,
        reason="destructive_action_blocked_by_policy",
    )
