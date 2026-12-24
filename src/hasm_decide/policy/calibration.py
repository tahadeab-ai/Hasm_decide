"""Calibration and abstention policy helpers."""

from __future__ import annotations

from typing import Optional

import numpy as np

from hasm_decide.contracts import ABSTENTION_IDS


def apply_temperature_scaling(
    logits: dict[str, float],
    temperature: float = 1.0,
) -> dict[str, float]:
    """Apply numerically stable softmax with temperature scaling over logits."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if not logits:
        raise ValueError("logits must not be empty")

    keys = list(logits.keys())
    scaled = np.array([logits[k] / temperature for k in keys], dtype=np.float64)
    shifted = scaled - np.max(scaled)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals)

    result = {k: float(p) for k, p in zip(keys, probs)}
    return result


def apply_abstention(
    probabilities: dict[str, float],
    abstain_threshold: float = 0.60,
    fallback_id: str = "REVIEW",
) -> tuple[str, bool, Optional[str]]:
    """Select top-1 candidate or abstain when confidence is below threshold."""
    if not probabilities:
        return fallback_id, True, "empty_probabilities"

    top_id, top_prob = max(probabilities.items(), key=lambda item: item[1])

    if top_id in ABSTENTION_IDS:
        return top_id, True, f"model_selected_{top_id.lower()}"

    if top_prob < abstain_threshold:
        return (
            fallback_id,
            True,
            f"confidence_{top_prob:.4f}_below_threshold_{abstain_threshold:.4f}",
        )

    return top_id, False, None
