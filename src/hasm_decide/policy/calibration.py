"""Calibration and option-count-aware (K-aware) abstention policy helpers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from hasm_decide.contracts import ABSTENTION_IDS


def k_bucket(num_options: int) -> str:
    """Map candidate count K to its calibration bucket."""
    if num_options <= 2:
        return "k_2"
    if num_options <= 5:
        return "k_3_5"
    return "k_6_plus"


class CalibrationConfig(BaseModel):
    """Serializable K-aware calibration and abstention configuration."""

    model_config = ConfigDict(extra="forbid")

    version: str = "2.0.0"
    temperature: float = 1.0
    temp_by_k_bucket: dict[str, float] = Field(
        default_factory=lambda: {"k_2": 1.0, "k_3_5": 1.0, "k_6_plus": 1.0}
    )
    threshold_by_k_bucket: dict[str, float] = Field(
        default_factory=lambda: {"k_2": 0.60, "k_3_5": 0.55, "k_6_plus": 0.45}
    )
    min_margin_by_k_bucket: dict[str, float] = Field(
        default_factory=lambda: {"k_2": 0.10, "k_3_5": 0.08, "k_6_plus": 0.05}
    )
    max_norm_entropy: float = 0.90
    ood_candidate_threshold: float = 0.25
    target_max_far: float = 0.05
    fallback_id: str = "REVIEW"

    def temperature_for_k(self, k: int) -> float:
        return float(self.temp_by_k_bucket.get(k_bucket(k), self.temperature))

    def threshold_for_k(self, k: int) -> float:
        return float(self.threshold_by_k_bucket.get(k_bucket(k), 0.60))

    def min_margin_for_k(self, k: int) -> float:
        return float(self.min_margin_by_k_bucket.get(k_bucket(k), 0.0))

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationConfig":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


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

    return {k: float(p) for k, p in zip(keys, probs)}


def normalized_entropy(probabilities: dict[str, float]) -> float:
    """Compute normalized Shannon entropy H(p) / log(K) in [0.0, 1.0]."""
    k = len(probabilities)
    if k <= 1:
        return 0.0
    vals = np.array(list(probabilities.values()), dtype=np.float64)
    vals = np.clip(vals, 1e-12, 1.0)
    h = -float(np.sum(vals * np.log(vals)))
    return float(max(0.0, min(1.0, h / math.log(k))))


def apply_abstention(
    probabilities: dict[str, float],
    abstain_threshold: float = 0.60,
    fallback_id: str = "REVIEW",
) -> tuple[str, bool, Optional[str]]:
    """Backward-compatible Phase 0/1 top-1 confidence threshold abstention."""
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


def apply_k_aware_abstention(
    probabilities: dict[str, float],
    config: CalibrationConfig,
) -> tuple[str, bool, Optional[str]]:
    """Apply K-aware confidence, margin, normalized entropy, and OOD candidate checks."""
    if not probabilities:
        return config.fallback_id, True, "empty_probabilities"

    k = len(probabilities)
    ordered = sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    top_id, top_prob = ordered[0]
    second_prob = ordered[1][1] if k > 1 else 0.0
    margin = top_prob - second_prob
    fallback = "NO_MATCH" if "NO_MATCH" in probabilities and "REVIEW" not in probabilities else config.fallback_id

    if top_id in ABSTENTION_IDS:
        return top_id, True, f"model_selected_{top_id.lower()}"

    # Check explicit OOD candidate probability mass if present.
    ood_scores = [(cid, probabilities[cid]) for cid in ABSTENTION_IDS if cid in probabilities]
    if ood_scores:
        best_ood_id, best_ood_prob = max(ood_scores, key=lambda item: item[1])
        if best_ood_prob >= config.ood_candidate_threshold:
            return (
                best_ood_id,
                True,
                f"ood_candidate_{best_ood_id}_{best_ood_prob:.4f}_ge_{config.ood_candidate_threshold:.4f}",
            )

    norm_h = normalized_entropy(probabilities)
    if norm_h > config.max_norm_entropy:
        return (
            fallback,
            True,
            f"norm_entropy_{norm_h:.4f}_gt_{config.max_norm_entropy:.4f}",
        )

    thresh = config.threshold_for_k(k)
    if top_prob < thresh:
        return (
            fallback,
            True,
            f"confidence_{top_prob:.4f}_below_k_threshold_{thresh:.4f}_k{k}",
        )

    min_margin = config.min_margin_for_k(k)
    if margin < min_margin:
        return (
            fallback,
            True,
            f"margin_{margin:.4f}_below_k_min_{min_margin:.4f}_k{k}",
        )

    return top_id, False, None


def _nll_for_temp(
    logits_list: Sequence[dict[str, float]],
    gold_ids: Sequence[str],
    temp: float,
) -> float:
    losses: list[float] = []
    for logits, gold in zip(logits_list, gold_ids):
        if gold not in logits:
            continue
        probs = apply_temperature_scaling(logits, temperature=temp)
        p = max(1e-12, min(1.0, probs[gold]))
        losses.append(-math.log(p))
    return float(np.mean(losses)) if losses else 0.0


def _fit_single_temperature(
    logits_list: Sequence[dict[str, float]],
    gold_ids: Sequence[str],
) -> float:
    """Pure-NumPy coarse-to-fine grid search minimizing NLL."""
    if not logits_list:
        return 1.0
    coarse = np.geomspace(0.25, 5.0, 28)
    best_t = 1.0
    best_loss = _nll_for_temp(logits_list, gold_ids, 1.0)
    for t in coarse:
        loss = _nll_for_temp(logits_list, gold_ids, float(t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)

    fine = np.linspace(max(0.15, best_t * 0.75), best_t * 1.25, 21)
    for t in fine:
        loss = _nll_for_temp(logits_list, gold_ids, float(t))
        if loss < best_loss:
            best_loss = loss
            best_t = float(t)
    return round(best_t, 4)


def fit_calibration_params(
    cal_logits_list: Sequence[dict[str, float]],
    cal_cases: Sequence[Any],
    *,
    target_max_far: float = 0.05,
    min_in_domain_coverage: float = 0.80,
) -> CalibrationConfig:
    """Fit K-aware temperature and balanced abstention thresholds on calibration split.

    Temperatures minimize NLL on in-domain cases plus OOD cases whose gold label
    is explicitly present in candidates. Threshold search prioritizes
    ``FAR <= target_max_far`` while protecting in-domain accuracy, coverage, and
    worst-domain accuracy drop.
    """
    if len(cal_logits_list) != len(cal_cases):
        raise ValueError("cal_logits_list and cal_cases must have the same length")

    gold_ids = [
        str(c["gold_id"] if isinstance(c, dict) else c.gold_id) for c in cal_cases
    ]
    is_ood_flags = [
        bool(c["is_ood"] if isinstance(c, dict) else c.is_ood) for c in cal_cases
    ]
    domains = [
        str(c.get("domain", "default") if isinstance(c, dict) else getattr(c, "domain", "default"))
        for c in cal_cases
    ]

    # Temperature fitting: in-domain + explicit OOD candidates only
    temp_logits: list[dict[str, float]] = []
    temp_golds: list[str] = []
    for lg, g, is_ood in zip(cal_logits_list, gold_ids, is_ood_flags):
        if (not is_ood) or (g in lg):
            temp_logits.append(lg)
            temp_golds.append(g)

    global_temp = _fit_single_temperature(temp_logits or cal_logits_list, temp_golds or gold_ids)
    temp_by_bucket: dict[str, float] = {}
    for bucket in ("k_2", "k_3_5", "k_6_plus"):
        b_logits = [lg for lg in temp_logits if k_bucket(len(lg)) == bucket]
        b_golds = [g for lg, g in zip(temp_logits, temp_golds) if k_bucket(len(lg)) == bucket]
        temp_by_bucket[bucket] = (
            _fit_single_temperature(b_logits, b_golds) if len(b_logits) >= 8 else global_temp
        )

    scaled_probs: list[dict[str, float]] = [
        apply_temperature_scaling(lg, temperature=temp_by_bucket[k_bucket(len(lg))])
        for lg in cal_logits_list
    ]

    ood_indices = [i for i, flag in enumerate(is_ood_flags) if flag]
    id_indices = [i for i, flag in enumerate(is_ood_flags) if not flag]

    # Baseline un-abstained in-domain per-domain accuracy (to measure worst-domain drop)
    dom_indices: dict[str, list[int]] = {}
    for i in id_indices:
        dom_indices.setdefault(domains[i], []).append(i)
    base_dom_acc: dict[str, float] = {}
    for d, idxs in dom_indices.items():
        base_dom_acc[d] = sum(
            1 for i in idxs if max(scaled_probs[i].items(), key=lambda x: x[1])[0] == gold_ids[i]
        ) / len(idxs)

    best_feasible_cfg: CalibrationConfig | None = None
    best_feasible_score = (-1e9,)
    best_fallback_cfg: CalibrationConfig | None = None
    best_fallback_score = (-1e9, -1e9)  # (-far, balanced_obj)

    thresh_scales = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85)
    margin_vals = (0.0, 0.05, 0.10, 0.15)
    entropy_vals = (0.98, 0.90, 0.82, 0.74)
    ood_vals = (0.08, 0.12, 0.18, 0.25, 0.35)

    for base_th in thresh_scales:
        th_map = {
            "k_2": round(min(0.98, max(0.50, base_th + 0.08)), 4),
            "k_3_5": round(min(0.95, max(0.28, base_th)), 4),
            "k_6_plus": round(min(0.90, max(0.18, base_th - 0.10)), 4),
        }
        for mg in margin_vals:
            mg_map = {"k_2": mg, "k_3_5": round(mg * 0.8, 4), "k_6_plus": round(mg * 0.6, 4)}
            for ent in entropy_vals:
                for ood_th in ood_vals:
                    cand_cfg = CalibrationConfig(
                        temperature=global_temp,
                        temp_by_k_bucket=temp_by_bucket,
                        threshold_by_k_bucket=th_map,
                        min_margin_by_k_bucket=mg_map,
                        max_norm_entropy=ent,
                        ood_candidate_threshold=ood_th,
                        target_max_far=target_max_far,
                    )
                    false_accepts = 0
                    for i in ood_indices:
                        sel, abst, _ = apply_k_aware_abstention(scaled_probs[i], cand_cfg)
                        if (not abst) and (sel not in ABSTENTION_IDS):
                            false_accepts += 1
                    far = (false_accepts / len(ood_indices)) if ood_indices else 0.0

                    id_kept = 0
                    id_correct = 0
                    dom_correct: dict[str, int] = {d: 0 for d in dom_indices}
                    for i in id_indices:
                        sel, abst, _ = apply_k_aware_abstention(scaled_probs[i], cand_cfg)
                        if not abst:
                            id_kept += 1
                            if sel == gold_ids[i]:
                                id_correct += 1
                                dom_correct[domains[i]] += 1
                        elif sel == gold_ids[i]:
                            dom_correct[domains[i]] += 1

                    id_cov = (id_kept / len(id_indices)) if id_indices else 0.0
                    id_acc = (id_correct / len(id_indices)) if id_indices else 0.0
                    worst_drop = 0.0
                    for d, idxs in dom_indices.items():
                        d_acc = dom_correct[d] / len(idxs)
                        worst_drop = max(worst_drop, base_dom_acc[d] - d_acc)

                    balanced = id_acc + 0.5 * id_cov - 0.5 * worst_drop

                    if far <= target_max_far and id_cov >= min_in_domain_coverage:
                        if (balanced,) > best_feasible_score:
                            best_feasible_score = (balanced,)
                            best_feasible_cfg = cand_cfg
                    elif far <= target_max_far and best_feasible_cfg is None:
                        if (balanced,) > best_feasible_score:
                            best_feasible_score = (balanced,)
                            best_feasible_cfg = cand_cfg

                    if id_cov >= 0.70:
                        fb_key = (-round(far, 6), round(balanced, 6))
                        if fb_key > best_fallback_score:
                            best_fallback_score = fb_key
                            best_fallback_cfg = cand_cfg

    if best_feasible_cfg is not None:
        return best_feasible_cfg
    if best_fallback_cfg is not None:
        return best_fallback_cfg
    return CalibrationConfig(
        temperature=global_temp,
        temp_by_k_bucket=temp_by_bucket,
        target_max_far=target_max_far,
    )
