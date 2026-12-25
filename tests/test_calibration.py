"""Unit tests for K-aware calibration and fitting."""

from __future__ import annotations

from pathlib import Path

from hasm_decide.policy.calibration import (
    CalibrationConfig,
    apply_k_aware_abstention,
    fit_calibration_params,
    k_bucket,
    normalized_entropy,
)


def test_k_bucket_mapping() -> None:
    assert k_bucket(2) == "k_2"
    assert k_bucket(4) == "k_3_5"
    assert k_bucket(5) == "k_3_5"
    assert k_bucket(10) == "k_6_plus"


def test_normalized_entropy_bounds() -> None:
    assert normalized_entropy({"a": 1.0, "b": 0.0}) < 0.01
    assert normalized_entropy({"a": 0.5, "b": 0.5}) > 0.99


def test_k_aware_abstention_checks_ood_and_margin() -> None:
    cfg = CalibrationConfig(
        threshold_by_k_bucket={"k_2": 0.6, "k_3_5": 0.5, "k_6_plus": 0.35},
        min_margin_by_k_bucket={"k_2": 0.15, "k_3_5": 0.10, "k_6_plus": 0.05},
        max_norm_entropy=0.9,
        ood_candidate_threshold=0.25,
    )
    # OOD candidate triggers abstention even when top-1 > threshold
    sel, abst, reason = apply_k_aware_abstention({"a": 0.65, "REVIEW": 0.30, "b": 0.05}, cfg)
    assert abst is True
    assert sel == "REVIEW"
    assert "ood_candidate" in (reason or "")

    # Low margin triggers abstention
    sel2, abst2, reason2 = apply_k_aware_abstention({"a": 0.52, "b": 0.48}, cfg)
    assert abst2 is True
    assert "below" in (reason2 or "") or "norm_entropy" in (reason2 or "")

    # Strong 10-option prediction passes with lower k_6_plus threshold
    ten_probs = {"a": 0.55, **{f"o{i}": 0.05 for i in range(9)}}
    sel3, abst3, _ = apply_k_aware_abstention(ten_probs, cfg)
    assert abst3 is False
    assert sel3 == "a"


def test_fit_calibration_params_roundtrip(tmp_path: Path) -> None:
    cal_logits = [
        {"a": 3.0, "b": -1.0, "REVIEW": -2.0},
        {"a": -1.0, "b": 3.0, "REVIEW": -2.0},
        {"a": 0.2, "b": 0.1, "REVIEW": 2.5},
        {"a": 0.1, "b": 0.2, "REVIEW": 2.0},
    ]
    cal_cases = [
        {"gold_id": "a", "is_ood": False},
        {"gold_id": "b", "is_ood": False},
        {"gold_id": "REVIEW", "is_ood": True},
        {"gold_id": "REVIEW", "is_ood": True},
    ]
    cfg = fit_calibration_params(cal_logits, cal_cases, target_max_far=0.05)
    save_path = tmp_path / "calibration.json"
    cfg.save(save_path)
    loaded = CalibrationConfig.load(save_path)
    assert loaded.target_max_far == 0.05
    assert loaded.temperature > 0.0
