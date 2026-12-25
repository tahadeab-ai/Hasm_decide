"""Reusable adapters for Hugging Face typed-decision baselines.

NOTE: This module never downloads model weights at import time. It is designed
to run inside GPU evaluation environments (e.g. Kaggle GPU).
"""

from __future__ import annotations

import time
from typing import Any

from hasm_decide.contracts import DecisionCase, DecisionResponse, TaskType, TimingMs
from hasm_decide.policy.calibration import (
    CalibrationConfig,
    apply_abstention,
    apply_k_aware_abstention,
)
from hasm_decide.policy.safety_gate import evaluate_permission


def case_to_question_spec(case: DecisionCase) -> dict[str, Any]:
    """Convert a DecisionCase into the typed-decision question dict format."""
    if case.task_type == TaskType.score:
        criteria: dict[str, str] | list[str] = [opt.label for opt in case.candidates]
    elif case.task_type == TaskType.noul:
        criteria = {opt.id: opt.label for opt in case.candidates}
        criteria.setdefault("false", "لا")
        criteria.setdefault("true", "نعم")
    else:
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


def extract_answer_probs(
    output: dict[str, Any],
    qid: str = "decision",
    candidate_ids: list[str] | None = None,
) -> dict[str, float]:
    """Extract probability dictionary from QARAR / Laya / Laya-Arabic responses.

    Handles:
      - choice: ans['probabilities'] or ans['probs'] dict
      - noul: scalar ans['noul'] (P(true)) -> {'false': 1-p, 'true': p}
      - score: list/dict mapped back to candidate_ids
    """
    ans = output.get("answers", {}).get(qid, output)
    if not isinstance(ans, dict):
        return {}

    for key in ("probabilities", "probs"):
        if key in ans:
            raw = ans[key]
            if isinstance(raw, dict):
                return {str(k): float(v) for k, v in raw.items()}
            if isinstance(raw, list) and candidate_ids and len(raw) == len(candidate_ids):
                return {cid: float(v) for cid, v in zip(candidate_ids, raw)}

    if "noul" in ans and isinstance(ans["noul"], (int, float)):
        p_true = max(0.0, min(1.0, float(ans["noul"])))
        return {"false": 1.0 - p_true, "true": p_true}

    if "choice" in ans:
        choice = str(ans["choice"])
        conf = float(ans.get("answer_confidence", ans.get("confidence", 1.0)))
        return {choice: max(0.0, min(1.0, conf))}

    return {}


def build_response_from_probs(
    case: DecisionCase,
    raw_probs: dict[str, float],
    *,
    pack_used: str,
    preprocess_ms: float,
    inference_ms: float,
    abstain_threshold: float = 0.60,
    calibration_config: CalibrationConfig | None = None,
) -> DecisionResponse:
    """Apply abstention (flat or K-aware) and safety gate to raw model probabilities."""
    t_post = time.perf_counter()
    candidate_ids = [opt.id for opt in case.candidates]
    probs = normalize_probabilities(raw_probs, candidate_ids)

    if calibration_config is not None:
        selected_id, abstained, abstain_reason = apply_k_aware_abstention(probs, calibration_config)
    else:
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


class QararDecisionAdapter:
    """Typed-decision adapter for nomeda-lab/qarar supporting choice, noul, and score."""

    def __init__(self, model: Any, pack_used: str = "nomeda-lab/qarar@5b0e02eb") -> None:
        self.model = model
        self.pack_used = pack_used

    def predict(
        self,
        case: DecisionCase,
        *,
        calibration_config: CalibrationConfig | None = None,
        abstain_threshold: float = 0.60,
    ) -> tuple[DecisionResponse, dict[str, Any]]:
        t0 = time.perf_counter()
        qs = case_to_question_spec(case)
        t1 = time.perf_counter()
        raw_out = self.model.predict(state=case.state.raw_text, questions=qs)
        t2 = time.perf_counter()
        candidate_ids = [opt.id for opt in case.candidates]
        probs = extract_answer_probs(raw_out, "decision", candidate_ids=candidate_ids)
        resp = build_response_from_probs(
            case,
            probs,
            pack_used=self.pack_used,
            preprocess_ms=(t1 - t0) * 1000.0,
            inference_ms=(t2 - t1) * 1000.0,
            abstain_threshold=abstain_threshold,
            calibration_config=calibration_config,
        )
        return resp, raw_out
