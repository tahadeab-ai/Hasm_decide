"""PyTorch -> ONNX FP32 -> Compact Format Ladder (FP16 / Weight-Only INT8 / Static QDQ INT8)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from eval.metrics import accuracy, compute_slice_metrics, ece, false_acceptance_rate, macro_f1
from hasm_decide.contracts import DecisionCase
from hasm_decide.policy.calibration import (
    CalibrationConfig,
    apply_k_aware_abstention,
    apply_temperature_scaling,
)


def compute_full_slice_metrics(
    cases: list[DecisionCase],
    logits_list: list[np.ndarray],
    cal_cfg: CalibrationConfig,
) -> tuple[dict[str, Any], list[str]]:
    """Compute complete Suite A slice metrics (overall, dialect, domain, tags)."""
    records: list[dict[str, Any]] = []
    preds: list[str] = []
    for case, raw_arr in zip(cases, logits_list):
        cids = [o.id for o in case.candidates]
        vec = np.asarray(raw_arr, dtype=np.float64).reshape(-1)[: len(cids)]
        temp = cal_cfg.temperature_for_k(len(cids))
        probs = apply_temperature_scaling({cid: float(vec[i]) for i, cid in enumerate(cids)}, temp)
        sel, abst, _ = apply_k_aware_abstention(probs, cal_cfg)
        preds.append(sel)
        records.append(
            {
                "case_id": case.case_id,
                "group_id": case.group_id,
                "dialect": case.dialect,
                "domain": case.domain,
                "is_ood": case.is_ood,
                "tags": list(case.tags),
                "gold_id": case.gold_id,
                "selected_id": sel,
                "abstained": abst,
                "probabilities": probs,
                "schema_error": False,
            }
        )
    out = {
        "overall": compute_slice_metrics(records),
        "by_dialect": {
            d: compute_slice_metrics([r for r in records if r["dialect"] == d])
            for d in ("msa", "yemeni", "mixed")
        },
        "by_domain": {
            d: compute_slice_metrics([r for r in records if r["domain"] == d])
            for d in ("mcp_routing", "silent_exec", "doc_triage", "ood_abstention")
        },
        "by_tag": {
            t: compute_slice_metrics([r for r in records if t in r["tags"]])
            for t in ("negation", "minimal_pair", "arabic_digits", "opt_2", "opt_5", "opt_10")
            if any(t in r["tags"] for r in records)
        },
    }
    return out, preds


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
    """Compare candidate logits against a reference across all evaluation cases."""
    n = len(cases)
    flips = 0
    max_prob_diff = 0.0
    ref_golds, ref_preds, ref_probs = [], [], []
    c_preds, c_probs, c_absts, is_oods = [], [], [], []

    for case, r_arr, c_arr in zip(cases, ref_logits_list, cand_logits_list):
        cids = [o.id for o in case.candidates]
        r_vec = np.asarray(r_arr, dtype=np.float64).reshape(-1)[: len(cids)]
        c_vec = np.asarray(c_arr, dtype=np.float64).reshape(-1)[: len(cids)]
        temp = cal_cfg.temperature_for_k(len(cids))

        rp = apply_temperature_scaling({cid: float(r_vec[i]) for i, cid in enumerate(cids)}, temp)
        cp = apply_temperature_scaling({cid: float(c_vec[i]) for i, cid in enumerate(cids)}, temp)
        for cid in cids:
            max_prob_diff = max(max_prob_diff, abs(rp[cid] - cp[cid]))

        rs, _, _ = apply_k_aware_abstention(rp, cal_cfg)
        cs, ca, _ = apply_k_aware_abstention(cp, cal_cfg)
        if rs != cs:
            flips += 1

        ref_golds.append(str(case.gold_id))
        ref_preds.append(rs)
        ref_probs.append(rp)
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


def convert_fp32_to_fp16(fp32_path: str | Path, fp16_path: str | Path) -> Path:
    """Convert ONNX FP32 to FP16 keeping LayerNorm/Softmax/IO in FP32."""
    import onnx
    from onnxconverter_common import float16

    model = onnx.load(str(fp32_path))
    block = [
        "LayerNormalization",
        "SkipLayerNormalization",
        "Softmax",
        "ReduceMean",
        "Pow",
        "Sqrt",
        "Cast",
        "Where",
        "Equal",
        "NonZero",
        "TopK",
        "ArgMax",
    ]
    try:
        model_fp16 = float16.convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=block,
            disable_shape_infer=False,
        )
    except Exception:
        model_fp16 = float16.convert_float_to_float16(
            model,
            keep_io_types=True,
            op_block_list=block,
            disable_shape_infer=True,
        )
    dst = Path(fp16_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model_fp16, str(dst))
    return dst


def convert_weight_only_int8(
    fp32_path: str | Path,
    out_path: str | Path,
    *,
    exclude_prefixes: list[str] | None = None,
) -> Path:
    """Weight-only MatMul INT8 quantization (excluding embeddings and head ops)."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model = onnx.load(str(fp32_path))
    exclude = []
    for node in model.graph.node:
        if node.op_type not in ("MatMul", "Gemm"):
            exclude.append(node.name)
            continue
        if exclude_prefixes and any(p.lower() in node.name.lower() for p in exclude_prefixes):
            exclude.append(node.name)
    dst = Path(out_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=exclude,
    )
    return dst


def _check_sla_gates(slices: dict[str, Any]) -> dict[str, bool]:
    ov = slices["overall"]
    return {
        "oos_zero": ov["out_of_schema_rate"] == 0.0,
        "yemeni_gt_07524": slices["by_dialect"]["yemeni"]["accuracy"] > 0.7524,
        "msa_ge_08067": slices["by_dialect"]["msa"]["accuracy"] >= 0.8067,
        "ece_le_008": ov["ece"] <= 0.08,
        "far_le_005": ov["false_acceptance_rate"] <= 0.05,
    }


def export_compact_onnx_ladder(
    *,
    fp32_onnx_path: str | Path,
    out_dir: str | Path,
    cases: list[DecisionCase],
    ref_pt_logits: list[np.ndarray],
    run_onnx_logits_fn: Callable[[Path], list[np.ndarray]],
    cal_cfg: CalibrationConfig,
    head_node_prefixes: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate ONNX FP32 vs compact candidates (FP16, weight-only INT8) and pick smallest PASS."""
    import shutil

    fp32_path = Path(fp32_onnx_path)
    work_dir = Path(out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = fp32_path.parent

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
    fp32_slices, _ = compute_full_slice_metrics(cases, onnx_fp32_logits, cal_cfg)
    pt_slices, _ = compute_full_slice_metrics(cases, ref_pt_logits, cal_cfg)

    candidates_report: dict[str, Any] = {}
    cand_paths: dict[str, Path] = {}

    builders = [
        ("fp16", tmp_dir / f"{fp32_path.stem}_fp16.onnx", lambda s, d: convert_fp32_to_fp16(s, d)),
        (
            "weight_only_int8",
            tmp_dir / f"{fp32_path.stem}_wo_int8.onnx",
            lambda s, d: convert_weight_only_int8(
                s, d, exclude_prefixes=(head_node_prefixes or []) + ["embed"]
            ),
        ),
    ]

    for cname, cpath, build_fn in builders:
        try:
            build_fn(fp32_path, cpath)
            lgs = run_onnx_logits_fn(cpath)
            par = compute_parity_metrics(
                cases,
                onnx_fp32_logits,
                lgs,
                cal_cfg,
                max_flip_rate=0.02,
                max_ece_delta=0.015,
                max_far=0.05,
            )
            slices, preds = compute_full_slice_metrics(cases, lgs, cal_cfg)
            sla = _check_sla_gates(slices)
            size_mb = round(cpath.stat().st_size / (1024**2), 2)
            eligible = bool(par["gate_pass"] and all(sla.values()))
            candidates_report[cname] = {
                "size_mb": size_mb,
                "cpu_smoke_ok": True,
                "parity": par,
                "sla_gates": sla,
                "slices": slices,
                "eligible": eligible,
                "preds": preds,
            }
            cand_paths[cname] = cpath
        except Exception as exc:  # noqa: BLE001
            candidates_report[cname] = {
                "cpu_smoke_ok": False,
                "error": str(exc),
                "eligible": False,
            }

    # Select smallest passing candidate; fallback to fp32 only if all compact candidates fail
    passing = [
        (data["size_mb"], cname)
        for cname, data in candidates_report.items()
        if data.get("eligible")
    ]
    if passing:
        passing.sort()
        winner_format = passing[0][1]
        winner_src = cand_paths[winner_format]
        winner_filename = "model_fp16.onnx" if winner_format == "fp16" else "model_int8.onnx"
        winner_slices = candidates_report[winner_format]["slices"]
        winner_preds = candidates_report[winner_format]["preds"]
    else:
        winner_format = "fp32"
        winner_src = fp32_path
        winner_filename = "model_fp32.onnx"
        winner_slices = fp32_slices
        winner_preds = compute_full_slice_metrics(cases, onnx_fp32_logits, cal_cfg)[1]

    winner_dst = work_dir / winner_filename
    shutil.copy2(winner_src, winner_dst)

    # Strip large prediction lists from persisted candidate summary
    clean_cands = {
        k: {ck: cv for ck, cv in v.items() if ck != "preds"} for k, v in candidates_report.items()
    }

    return {
        "winner_format": winner_format,
        "winner_filename": winner_filename,
        "winner_size_mb": round(winner_dst.stat().st_size / (1024**2), 2),
        "fp32_onnx_size_mb": round(fp32_path.stat().st_size / (1024**2), 2),
        "pytorch_fp32_slices": pt_slices,
        "onnx_fp32_vs_pytorch_fp32": fp32_parity,
        "onnx_fp32_slices": fp32_slices,
        "candidates": clean_cands,
        "winner_slices": winner_slices,
        "winner_sla_gates": _check_sla_gates(winner_slices),
        "winner_preds": winner_preds,
    }
