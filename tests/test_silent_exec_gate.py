"""Unit tests for the silent-exec pre-execution gate."""

from __future__ import annotations

import inspect

from hasm_decide.contracts import CandidateOption, PermissionVerdict, RiskTier
from hasm_decide.integrations.silent_exec_gate import GateAction, check_silent_exec_gate

CANDS = [
    CandidateOption(id="ls", label="عرض الملفات فقط", risk_tier=RiskTier.READ_ONLY),
    CandidateOption(id="dry_clean", label="محاكاة تنظيف", risk_tier=RiskTier.REVERSIBLE),
    CandidateOption(id="git_push", label="دفع الكود", risk_tier=RiskTier.MUTATING),
    CandidateOption(id="rm_all", label="حذف نهائي", risk_tier=RiskTier.DESTRUCTIVE),
]


def test_gate_maps_all_risk_tiers() -> None:
    g0 = check_silent_exec_gate(
        selected_id="ls", abstained=False, candidates=CANDS,
        expected_state_version="sv1", actual_state_version="sv1",
    )
    assert g0.action == GateAction.EXECUTE
    assert g0.permission_verdict == PermissionVerdict.ALLOW_READ_ONLY

    g1 = check_silent_exec_gate(
        selected_id="dry_clean", abstained=False, candidates=CANDS,
        expected_state_version="sv1", actual_state_version="sv1",
    )
    assert g1.action == GateAction.DRY_RUN

    g2 = check_silent_exec_gate(
        selected_id="git_push", abstained=False, candidates=CANDS,
        expected_state_version="sv1", actual_state_version="sv1",
    )
    assert g2.action == GateAction.CONFIRM

    g3 = check_silent_exec_gate(
        selected_id="rm_all", abstained=False, candidates=CANDS,
        expected_state_version="sv1", actual_state_version="sv1",
    )
    assert g3.action == GateAction.BLOCK
    assert g3.permission_verdict == PermissionVerdict.BLOCK_DESTRUCTIVE


def test_gate_blocks_state_mismatch_and_confirms_abstention() -> None:
    gm = check_silent_exec_gate(
        selected_id="ls", abstained=False, candidates=CANDS,
        expected_state_version="sv1", actual_state_version="sv2",
    )
    assert gm.action == GateAction.BLOCK
    assert gm.state_version_verified is False

    ga = check_silent_exec_gate(
        selected_id="REVIEW", abstained=True, candidates=CANDS,
        expected_state_version="sv1", actual_state_version="sv1",
    )
    assert ga.action == GateAction.CONFIRM
    assert ga.permission_verdict == PermissionVerdict.ABSTAIN_REVIEW


def test_gate_accepts_no_confidence_parameter() -> None:
    sig = inspect.signature(check_silent_exec_gate)
    assert not (set(sig.parameters.keys()) & {"confidence", "probability", "probabilities", "score"})
