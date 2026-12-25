"""PyTorch -> ONNX FP32 -> Dynamic/Selective INT8 exporter with parity gating."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from eval.metrics import accuracy, ece, false_acceptance_rate, macro_f1
from hasm_decide.contracts import DecisionCase
from hasm_decide.policy.calibration import (
    CalibrationConfig,
    apply_k_aware_abstention,
    apply_temperature_scaling,
)


def quantize_onnx_int8(
    fp32_path: str | Path,
    int8_path: str | Path,
    *,
    exclude_head_nodes: list[str] | None = None,
) -> Path:
    """Quantize an ONNX FP32 graph to dynamic INT8 (full or selective head-FP32)."""
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src = Path(fp32_path)
    dst = Path(int8_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
        nodes_to_exclude=exclude_head_nodes or [],
    )
    return dst


def compute_parity_metrics(
    cases: list[DecisionCase],
    ref_logits_list: list[np.ndarray],
    cand_logits_list: list[np.ndarray],
    cal_cfg: CalibrationConfig,
    *,
    max_flip_rate: float = 0.02,
    max_ece_delta: float = 0.015,
    max_far: float = 0.05,
    max_prob_diff_limit: float | None = None,
) -> dict[str, Any]:
    """Compare candidate model logits against a reference across all evaluation cases."""
    n = len(cases)
    flips = 0
    max_prob_diff = 0.0
    ref_golds, ref_preds, ref_probs, ref_absts, is_oods = [], [], [], [], []
    c_preds, c_probs, c_absts = [], [], []

    for case, r_arr, c_arr in zip(cases, ref_logits_list, cand_logits_list):
        cids = [o.id for o in case.candidates]
        r_vec = np.asarray(r_arr, dtype=np.float64).reshape(-1)[: len(cids)]
        c_vec = np.asarray(c_arr, dtype=np.float64).reshape(-1)[: len(cids)]
        k = len(cids)
        temp = cal_cfg.temperature_for_k(k)

        rp = apply_temperature_scaling({cid: float(r_vec[i]) for i, cid in enumerate(cids)}, temp)
        cp = apply_temperature_scaling({cid: float(c_vec[i]) for i, cid in enumerate(cids)}, temp)
        for cid in cids:
            max_prob_diff = max(max_prob_diff, abs(rp[cid] - cp[cid]))

        rs, ra, _ = apply_k_aware_abstention(rp, cal_cfg)
        cs, ca, _ = apply_k_aware_abstention(cp, cal_cfg)
        if rs != cs:
            flips += 1

        ref_golds.append(str(case.gold_id))
        ref_preds.append(rs)
        ref_probs.append(rp)
        ref_absts.append(ra)
        c_preds.append(cs)
        c_probs.append(cp)
        c_absts.append(ca)
        is_oods.append(bool(case.is_ood))

    flip_rate = flips / max(1, n)
    ref_ece = ece(ref_golds, ref_preds, ref_probs)
    cand_ece = ece(ref_golds, c_preds, c_probs)
    delta_ece = cand_ece - ref_ece
    cand_far = false_acceptance_rate(is_oods, c_absts, c_preds)

    gate_pass = (flip_rate <= max_flip_rate) and (delta_ece <= max_ece_delta) and (cand_far <= max_far)
    if max_prob_diff_limit is not None:
        gate_pass = gate_pass and (max_prob_diff < max_prob_diff_limit)

    return {
        "n": n,
        "accuracy": round(accuracy(ref_golds, c_preds), 4),
        "macro_f1": round(macro_f1(ref_golds, c_preds), 4),
        "ece": round(cand_ece, 4),
        "delta_ece": round(delta_ece, 4),
        "far": round(cand_far, 4),
        "flip_rate": round(flip_rate, 4),
        "flips": flips,
        "max_abs_prob_diff": round(max_prob_diff, 6),
        "gate_pass": bool(gate_pass),
    }


def export_and_verify_with_fallback(
    *,
    fp32_onnx_path: str | Path,
    int8_onnx_path: str | Path,
    cases: list[DecisionCase],
    ref_pt_logits: list[np.ndarray],
    run_onnx_logits_fn: Callable[[Path], list[np.ndarray]],
    cal_cfg: CalibrationConfig,
    head_node_prefixes: list[str] | None = None,
) -> dict[str, Any]:
    """Verify FP32 ONNX vs PyTorch, quantize INT8, and fall back to selective INT8 if needed."""
    fp32_path = Path(fp32_onnx_path)
    int8_path = Path(int8_onnx_path)

    onnx_fp32_logits = run_onnx_logits_fn(fp32_path)
    fp32_parity = compute_parity_metrics(
        cases,
        ref_pt_logits,
        onnx_fp32_logits,
        cal_cfg,
        max_flip_rate=0.005,
        max_ece_delta=0.015,
        max_far=1.0,
        max_prob_diff_limit=1e-2,
    )

    quant_mode = "dynamic_int8_full"
    quantize_onnx_int8(fp32_path, int8_path, exclude_head_nodes=[])
    int8_logits = run_onnx_logits_fn(int8_path)
    int8_parity = compute_parity_metrics(
        cases,
        onnx_fp32_logits,
        int8_logits,
        cal_cfg,
        max_flip_rate=0.02,
        max_ece_delta=0.015,
        max_far=0.05,
    )

    # Automatic fallback to selective INT8 (keep decision head nodes in FP32)
    if (not int8_parity["gate_pass"]) and head_node_prefixes:
        import onnx

        model_proto = onnx.load(str(fp32_path))
        exclude_nodes = [
            node.name
            for node in model_proto.graph.node
            if any(pref in node.name for pref in head_node_prefixes)
        ]
        if exclude_nodes:
            quant_mode = "selective_int8_head_fp32"
            quantize_onnx_int8(fp32_path, int8_path, exclude_head_nodes=exclude_nodes)
            int8_logits = run_onnx_logits_fn(int8_path)
            int8_parity = compute_parity_metrics(
                cases,
                onnx_fp32_logits,
                int8_logits,
                cal_cfg,
                max_flip_rate=0.02,
                max_ece_delta=0.015,
                max_far=0.05,
            )

    return {
        "quant_mode": quant_mode,
        "fp32_onnx_size_mb": round(fp32_path.stat().st_size / (1024**2), 2),
        "int8_onnx_size_mb": round(int8_path.stat().st_size / (1024**2), 2),
        "onnx_fp32_vs_pytorch_fp32": fp32_parity,
        "onnx_int8_vs_onnx_fp32": int8_parity,
        "overall_gate_pass": bool(fp32_parity["gate_pass"] and int8_parity["gate_pass"]),
    }
