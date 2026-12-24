"""Pure-NumPy evaluation metrics for calibrated decision systems."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Sequence

import numpy as np

from hasm_decide.contracts import ABSTENTION_IDS


def accuracy(gold_ids: Sequence[str], pred_ids: Sequence[str]) -> float:
    """Compute exact-match top-1 accuracy."""
    if not gold_ids:
        return 0.0
    if len(gold_ids) != len(pred_ids):
        raise ValueError("gold_ids and pred_ids must have the same length")
    correct = sum(1 for g, p in zip(gold_ids, pred_ids) if g == p)
    return float(correct / len(gold_ids))


def macro_f1(gold_ids: Sequence[str], pred_ids: Sequence[str]) -> float:
    """Compute macro-averaged F1 across all labels present in gold_ids or pred_ids."""
    if not gold_ids:
        return 0.0
    if len(gold_ids) != len(pred_ids):
        raise ValueError("gold_ids and pred_ids must have the same length")

    labels = sorted(set(gold_ids) | set(pred_ids))
    f1_scores: list[float] = []

    for label in labels:
        tp = sum(1 for g, p in zip(gold_ids, pred_ids) if g == label and p == label)
        fp = sum(1 for g, p in zip(gold_ids, pred_ids) if g != label and p == label)
        fn = sum(1 for g, p in zip(gold_ids, pred_ids) if g == label and p != label)
        denom = 2 * tp + fp + fn
        f1_scores.append(0.0 if denom == 0 else (2.0 * tp) / denom)

    return float(np.mean(f1_scores))


def nll(
    gold_ids: Sequence[str],
    probabilities_list: Sequence[dict[str, float]],
    eps: float = 1e-12,
) -> float:
    """Compute mean negative log-likelihood of the gold class probability clipped at eps."""
    if not gold_ids:
        return 0.0
    if len(gold_ids) != len(probabilities_list):
        raise ValueError("gold_ids and probabilities_list must have the same length")

    losses = []
    for gold, probs in zip(gold_ids, probabilities_list):
        p = float(np.clip(probs.get(gold, 0.0), eps, 1.0))
        losses.append(-float(np.log(p)))
    return float(np.mean(losses))


def brier_score(
    gold_ids: Sequence[str],
    probabilities_list: Sequence[dict[str, float]],
) -> float:
    """Compute multiclass Brier score: mean over samples of sum_k (p_k - y_k)^2."""
    if not gold_ids:
        return 0.0
    if len(gold_ids) != len(probabilities_list):
        raise ValueError("gold_ids and probabilities_list must have the same length")

    scores = []
    for gold, probs in zip(gold_ids, probabilities_list):
        keys = set(probs.keys()) | {gold}
        sample_score = sum(
            (probs.get(k, 0.0) - (1.0 if k == gold else 0.0)) ** 2 for k in keys
        )
        scores.append(sample_score)
    return float(np.mean(scores))


def ece(
    gold_ids: Sequence[str],
    pred_ids: Sequence[str],
    probabilities_list: Sequence[dict[str, float]],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) on top-1 confidence vs correctness.

    Formula:
        ECE = sum_{m=1}^{M} (|B_m| / N) * |acc(B_m) - conf(B_m)|
    where B_m is the set of samples whose top-1 probability falls in bin m,
    acc(B_m) is the empirical accuracy in bin m, and conf(B_m) is the mean
    top-1 confidence in bin m.
    """
    n = len(gold_ids)
    if n == 0:
        return 0.0
    if not (len(pred_ids) == n == len(probabilities_list)):
        raise ValueError("gold_ids, pred_ids, and probabilities_list must have the same length")
    if n_bins <= 0:
        raise ValueError(f"n_bins must be > 0, got {n_bins}")

    confidences = np.array(
        [max(probs.values()) if probs else 0.0 for probs in probabilities_list],
        dtype=np.float64,
    )
    correctness = np.array(
        [1.0 if g == p else 0.0 for g, p in zip(gold_ids, pred_ids)],
        dtype=np.float64,
    )

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    total_ece = 0.0

    for i in range(n_bins):
        lower = bin_edges[i]
        upper = bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences >= lower) & (confidences < upper)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bin_acc = float(np.mean(correctness[mask]))
        bin_conf = float(np.mean(confidences[mask]))
        total_ece += (count / n) * abs(bin_acc - bin_conf)

    return float(total_ece)


def risk_coverage(
    gold_ids: Sequence[str],
    pred_ids: Sequence[str],
    abstained_flags: Sequence[bool],
) -> dict[str, float | None]:
    """Return coverage rate, selective accuracy, and selective risk on non-abstained items.

    When coverage == 0.0 (zero non-abstained predictions), selective_accuracy and
    selective_risk are undefined and returned as None.
    """
    n = len(gold_ids)
    if n == 0:
        return {
            "coverage": 0.0,
            "selective_accuracy": None,
            "selective_risk": None,
        }
    if not (len(pred_ids) == n == len(abstained_flags)):
        raise ValueError("Inputs must have the same length")

    kept = [
        (g, p)
        for g, p, abst in zip(gold_ids, pred_ids, abstained_flags)
        if not abst
    ]
    coverage = len(kept) / n
    if not kept:
        return {
            "coverage": 0.0,
            "selective_accuracy": None,
            "selective_risk": None,
        }
    sel_acc = sum(1 for g, p in kept if g == p) / len(kept)
    return {
        "coverage": float(coverage),
        "selective_accuracy": float(sel_acc),
        "selective_risk": float(1.0 - sel_acc),
    }


def false_acceptance_rate(
    is_ood_flags: Sequence[bool],
    abstained_flags: Sequence[bool],
    pred_ids: Sequence[str],
) -> float:
    """Fraction of is_ood=True cases where abstained=False and pred_id is not REVIEW/NO_MATCH."""
    ood_indices = [i for i, flag in enumerate(is_ood_flags) if flag]
    if not ood_indices:
        return 0.0

    false_accepts = sum(
        1
        for i in ood_indices
        if (not abstained_flags[i]) and (pred_ids[i] not in ABSTENTION_IDS)
    )
    return float(false_accepts / len(ood_indices))


def out_of_schema_rate(num_errors: int, total: int) -> float:
    """Fraction of responses failing schema validation."""
    if total == 0:
        return 0.0
    return float(num_errors / total)


def paired_bootstrap_ci(
    group_ids: Sequence[str],
    metric_fn: Callable[[list[int]], float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute cluster-resampled paired bootstrap 95% confidence interval by group_id."""
    n = len(group_ids)
    if n == 0:
        return {"point": 0.0, "low": 0.0, "high": 0.0}

    point = float(metric_fn(list(range(n))))
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, gid in enumerate(group_ids):
        groups[gid].append(idx)

    unique_groups = sorted(groups.keys())
    num_groups = len(unique_groups)
    rng = np.random.default_rng(seed)

    samples = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        chosen = rng.integers(0, num_groups, size=num_groups)
        resampled_idx: list[int] = []
        for g_idx in chosen:
            resampled_idx.extend(groups[unique_groups[int(g_idx)]])
        samples[b] = metric_fn(resampled_idx)

    low = float(np.percentile(samples, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return {"point": point, "low": low, "high": high}


def paired_bootstrap_diff_ci(
    cases: Sequence[Any],
    preds_a: Sequence[Any],
    preds_b: Sequence[Any],
    metric_fn: Callable[[Sequence[Any], Sequence[Any]], float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Compute cluster-resampled paired bootstrap 95% CI on (metric(A) - metric(B)).

    Clusters are formed by ``case.group_id`` (or ``case["group_id"]`` for dicts).
    """
    n = len(cases)
    if n == 0:
        return {"point": 0.0, "low": 0.0, "high": 0.0}
    if not (len(preds_a) == n == len(preds_b)):
        raise ValueError("cases, preds_a, and preds_b must have the same length")

    point = float(metric_fn(cases, preds_a) - metric_fn(cases, preds_b))

    groups: dict[str, list[int]] = defaultdict(list)
    for idx, case in enumerate(cases):
        gid = case["group_id"] if isinstance(case, dict) else getattr(case, "group_id")
        groups[str(gid)].append(idx)

    unique_groups = sorted(groups.keys())
    num_groups = len(unique_groups)
    rng = np.random.default_rng(seed)

    diffs = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        chosen = rng.integers(0, num_groups, size=num_groups)
        resampled_idx: list[int] = []
        for g_idx in chosen:
            resampled_idx.extend(groups[unique_groups[int(g_idx)]])
        c_sub = [cases[i] for i in resampled_idx]
        a_sub = [preds_a[i] for i in resampled_idx]
        b_sub = [preds_b[i] for i in resampled_idx]
        diffs[b] = metric_fn(c_sub, a_sub) - metric_fn(c_sub, b_sub)

    low = float(np.percentile(diffs, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(diffs, 100.0 * (1.0 - alpha / 2.0)))
    return {"point": point, "low": low, "high": high}


def compute_slice_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute the full Phase 0/v0.1 metric suite for a slice of prediction records."""
    n = len(records)
    if n == 0:
        return {
            "n": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "nll": 0.0,
            "brier_score": 0.0,
            "ece": 0.0,
            "risk_coverage": {"coverage": 0.0, "selective_accuracy": None, "selective_risk": None},
            "false_acceptance_rate": 0.0,
            "out_of_schema_rate": 0.0,
        }

    labeled = [r for r in records if r.get("gold_id") is not None]
    gold_ids = [str(r["gold_id"]) for r in labeled]
    pred_ids = [str(r["selected_id"]) for r in labeled]
    probs_list = [r["probabilities"] for r in labeled]
    abstained_flags = [bool(r["abstained"]) for r in labeled]
    is_ood_flags = [bool(r["is_ood"]) for r in labeled]
    schema_errors = sum(1 for r in records if r.get("schema_error"))

    return {
        "n": n,
        "accuracy": accuracy(gold_ids, pred_ids),
        "macro_f1": macro_f1(gold_ids, pred_ids),
        "nll": nll(gold_ids, probs_list),
        "brier_score": brier_score(gold_ids, probs_list),
        "ece": ece(gold_ids, pred_ids, probs_list, n_bins=10),
        "risk_coverage": risk_coverage(gold_ids, pred_ids, abstained_flags),
        "false_acceptance_rate": false_acceptance_rate(
            is_ood_flags, abstained_flags, pred_ids
        ),
        "out_of_schema_rate": out_of_schema_rate(schema_errors, n),
    }
