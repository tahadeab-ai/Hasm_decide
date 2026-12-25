"""Unit tests for ONNX exporter parity metrics and Android ADB harness."""

from __future__ import annotations

import numpy as np

from eval.android_adb_bench.run_adb_bench import check_adb_devices
from hasm_decide.contracts import (
    CandidateOption,
    DecisionCase,
    RiskTier,
    SplitType,
    StatePayload,
    compute_state_version,
)
from hasm_decide.export.onnx_exporter import compute_parity_metrics
from hasm_decide.policy.calibration import CalibrationConfig


def _dummy_cases() -> list[DecisionCase]:
    return [
        DecisionCase(
            case_id="c1",
            group_id="g1",
            split=SplitType.test,
            domain="mcp_routing",
            language="ar",
            dialect="msa",
            source="unit",
            license="Apache-2.0",
            state=StatePayload(
                state_version=compute_state_version("بحث", "بحث"),
                raw_text="بحث",
                normalized_text="بحث",
            ),
            criterion="اختر",
            candidates=[
                CandidateOption(id="a", label="أ", risk_tier=RiskTier.READ_ONLY),
                CandidateOption(id="b", label="ب", risk_tier=RiskTier.READ_ONLY),
            ],
            gold_id="a",
            is_ood=False,
        ),
        DecisionCase(
            case_id="c2",
            group_id="g2",
            split=SplitType.test,
            domain="ood_abstention",
            language="ar",
            dialect="yemeni",
            source="unit",
            license="Apache-2.0",
            state=StatePayload(
                state_version=compute_state_version("طبخ", "طبخ"),
                raw_text="طبخ",
                normalized_text="طبخ",
            ),
            criterion="اختر",
            candidates=[
                CandidateOption(id="a", label="أ", risk_tier=RiskTier.READ_ONLY),
                CandidateOption(id="REVIEW", label="مراجعة", risk_tier=RiskTier.READ_ONLY),
            ],
            gold_id="REVIEW",
            is_ood=True,
        ),
    ]


def test_parity_metrics_pass_on_identical_logits() -> None:
    cases = _dummy_cases()
    cfg = CalibrationConfig(
        threshold_by_k_bucket={"k_2": 0.55, "k_3_5": 0.45, "k_6_plus": 0.35},
        ood_candidate_threshold=0.25,
    )
    logits = [np.array([3.0, -1.0]), np.array([-1.0, 3.0])]
    report = compute_parity_metrics(cases, logits, logits, cfg)
    assert report["gate_pass"] is True
    assert report["flip_rate"] == 0.0
    assert report["max_abs_prob_diff"] == 0.0
    assert report["far"] == 0.0


def test_parity_metrics_reject_flipped_logits() -> None:
    cases = _dummy_cases()
    cfg = CalibrationConfig(
        threshold_by_k_bucket={"k_2": 0.55, "k_3_5": 0.45, "k_6_plus": 0.35},
        ood_candidate_threshold=0.25,
    )
    ref = [np.array([3.0, -1.0]), np.array([-1.0, 3.0])]
    bad = [np.array([-1.0, 3.0]), np.array([3.0, -1.0])]
    report = compute_parity_metrics(cases, ref, bad, cfg, max_flip_rate=0.02)
    assert report["gate_pass"] is False
    assert report["flip_rate"] == 1.0


def test_adb_check_runs_cleanly() -> None:
    devices, raw = check_adb_devices()
    assert isinstance(devices, list)
    assert isinstance(raw, str)


def test_cast_feed_for_session_handles_bool_marker_mask() -> None:
    from hasm_decide.packs.core_onnx import cast_feed_for_session

    class _FakeInput:
        def __init__(self, name: str, typ: str) -> None:
            self.name = name
            self.type = typ

    class _FakeSession:
        def get_inputs(self):
            return [
                _FakeInput("input_ids", "tensor(int64)"),
                _FakeInput("marker_mask", "tensor(bool)"),
            ]

    feed = {
        "input_ids": np.array([[1, 2, 3]], dtype=np.int64),
        "marker_mask": np.array([[1, 1]], dtype=np.int64),
        "unused": np.array([99], dtype=np.int64),
    }
    casted = cast_feed_for_session(_FakeSession(), feed)
    assert set(casted.keys()) == {"input_ids", "marker_mask"}
    assert casted["input_ids"].dtype == np.int64
    assert casted["marker_mask"].dtype == np.bool_
