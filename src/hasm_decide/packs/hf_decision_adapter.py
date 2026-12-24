"""Reusable adapter helpers for Hugging Face typed-decision baselines.

NOTE: This module never downloads model weights at import time. It is designed
to run inside GPU evaluation environments (e.g. Kaggle GPU).
"""

from __future__ import annotations

import time
from typing import Any

from hasm_decide.contracts import DecisionCase, DecisionResponse, TimingMs
from hasm_decide.policy.calibration import apply_abstention
from hasm_decide.policy.safety_gate import evaluate_permission


def case_to_question_spec(case: DecisionCase) -> dict[str, Any]:
    """Convert a DecisionCase into the typed-decision question dict format."""
    criteria = {opt.id: opt.label for opt in case.candidates}
    return {
        "decision": {
            "type": case.task_type.value,
            "instructions": case.criterion,
            "criteria": criteria,
        }
    }


def normalize_probabilities(
    raw_probs: dict[str, float],
    candidate_ids: list[str],
) -> dict[str, float]:
    """Ensure every candidate id is present, non-negative, and sums to 1.0."""
    cleaned: dict[str, float] = {}
    for cid in candidate_ids:
        val = float(raw_probs.get(cid, 0.0))
        cleaned[cid] = max(0.0, min(1.0, val))

    total = sum(cleaned.values())
    if total <= 0.0:
        uniform = 1.0 / len(candidate_ids)
        return {cid: uniform for cid in candidate_ids}
    return {cid: val / total for cid, val in cleaned.items()}


def build_response_from_probs(
    case: DecisionCase,
    raw_probs: dict[str, float],
    *,
    pack_used: str,
    preprocess_ms: float,
    inference_ms: float,
    abstain_threshold: float = 0.60,
) -> DecisionResponse:
    """Apply abstention and safety gate to raw model probabilities."""
    t_post = time.perf_counter()
    candidate_ids = [opt.id for opt in case.candidates]
    probs = normalize_probabilities(raw_probs, candidate_ids)
    fallback_id = "NO_MATCH" if "NO_MATCH" in probs else "REVIEW"
    selected_id, abstained, abstain_reason = apply_abstention(
        probs,
        abstain_threshold=abstain_threshold,
        fallback_id=fallback_id,
    )
    verdict = evaluate_permission(
        selected_id=selected_id,
        abstained=abstained,
        candidates=case.candidates,
        state_version_verified=True,
    )
    post_ms = (time.perf_counter() - t_post) * 1000.0
    return DecisionResponse(
        case_id=case.case_id,
        state_version=case.state.state_version,
        selected_id=selected_id,
        abstained=abstained,
        abstain_reason=abstain_reason,
        probabilities=probs,
        permission_verdict=verdict,
        pack_used=pack_used,
        timing_ms=TimingMs(
            preprocess=round(preprocess_ms, 4),
            inference=round(inference_ms + post_ms, 4),
        ),
    )


def extract_answer_probs(output: dict[str, Any], qid: str = "decision") -> dict[str, float]:
    """Extract probability dictionary from QARAR / Laya / Laya-Arabic responses."""
    ans = output.get("answers", {}).get(qid, output)
    if isinstance(ans, dict):
        if "probabilities" in ans and isinstance(ans["probabilities"], dict):
            return {str(k): float(v) for k, v in ans["probabilities"].items()}
        if "probs" in ans and isinstance(ans["probs"], dict):
            return {str(k): float(v) for k, v in ans["probs"].items()}
        if "choice" in ans:
            choice = str(ans["choice"])
            conf = float(ans.get("answer_confidence", ans.get("confidence", 1.0)))
            return {choice: max(0.0, min(1.0, conf))}
    return {}
