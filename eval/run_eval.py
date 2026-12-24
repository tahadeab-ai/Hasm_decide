"""Unified JSONL evaluation runner for Hasm_decide."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from eval.metrics import accuracy, compute_slice_metrics, paired_bootstrap_ci
from hasm_decide.contracts import DecisionCase, DecisionResponse, RunManifest
from hasm_decide.manifest import build_manifest
from hasm_decide.packs.rule_baseline import PACK_ID, decide


def load_cases(input_path: str | Path) -> list[DecisionCase]:
    """Load and strictly validate DecisionCase records from a JSONL file."""
    cases: list[DecisionCase] = []
    with open(input_path, "r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            cases.append(DecisionCase.model_validate(json.loads(line)))
    return cases


def _percentile_summary(values: list[float]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.array(values, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def run_evaluation(
    *,
    input_path: str | Path,
    output_dir: str | Path,
    temperature: float = 1.0,
    abstain_threshold: float = 0.60,
    seed: int = 42,
    n_bootstrap: int = 1000,
) -> tuple[dict[str, Any], RunManifest]:
    """Evaluate the Phase 0 pack on a JSONL dataset and write artifacts."""
    in_path = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = load_cases(in_path)
    records: list[dict[str, Any]] = []
    predictions_payload: list[dict[str, Any]] = []

    pre_times: list[float] = []
    inf_times: list[float] = []

    for case in cases:
        response: DecisionResponse = decide(
            case,
            temperature=temperature,
            abstain_threshold=abstain_threshold,
        )
        # Re-validate explicitly to enforce 0% out-of-schema guarantee.
        DecisionResponse.model_validate(response.model_dump())

        pre_times.append(response.timing_ms.preprocess)
        inf_times.append(response.timing_ms.inference)

        pred_dict = response.model_dump(mode="json")
        predictions_payload.append(pred_dict)

        records.append(
            {
                "case_id": case.case_id,
                "group_id": case.group_id,
                "dialect": case.dialect,
                "domain": case.domain,
                "is_ood": case.is_ood,
                "tags": list(case.tags),
                "gold_id": case.gold_id,
                "selected_id": response.selected_id,
                "abstained": response.abstained,
                "probabilities": response.probabilities,
                "permission_verdict": response.permission_verdict.value,
                "schema_error": False,
            }
        )

    overall = compute_slice_metrics(records)
    labeled_records = [r for r in records if r.get("gold_id") is not None]
    if labeled_records:
        gold_all = [str(r["gold_id"]) for r in labeled_records]
        pred_all = [str(r["selected_id"]) for r in labeled_records]
        groups_all = [str(r["group_id"]) for r in labeled_records]
        overall["accuracy_bootstrap_95ci"] = paired_bootstrap_ci(
            groups_all,
            lambda idxs: accuracy(
                [gold_all[i] for i in idxs],
                [pred_all[i] for i in idxs],
            ),
            n_resamples=n_bootstrap,
            seed=seed,
        )

    by_dialect_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_domain_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_dialect_buckets[rec["dialect"]].append(rec)
        by_domain_buckets[rec["domain"]].append(rec)

    by_dialect = {
        dialect: compute_slice_metrics(by_dialect_buckets[dialect])
        for dialect in ("msa", "yemeni", "mixed")
        if dialect in by_dialect_buckets
    }
    by_domain = {
        domain: compute_slice_metrics(by_domain_buckets[domain])
        for domain in ("mcp_routing", "silent_exec", "doc_triage", "ood_abstention")
        if domain in by_domain_buckets
    }

    tracked_tags = (
        "negation",
        "minimal_pair",
        "arabic_digits",
        "unseen_option",
        "permuted_options",
        "opt_2",
        "opt_5",
        "opt_10",
    )
    by_tag_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        for tag in rec.get("tags", ()):
            by_tag_buckets[tag].append(rec)

    by_tag = {
        tag: compute_slice_metrics(by_tag_buckets[tag])
        for tag in tracked_tags
        if tag in by_tag_buckets
    }

    pre_p50, pre_p95 = _percentile_summary(pre_times)
    inf_p50, inf_p95 = _percentile_summary(inf_times)

    metrics: dict[str, Any] = {
        "overall": overall,
        "by_dialect": by_dialect,
        "by_domain": by_domain,
        "by_tag": by_tag,
        "timing_ms": {
            "preprocess_p50": round(pre_p50, 4),
            "preprocess_p95": round(pre_p95, 4),
            "inference_p50": round(inf_p50, 4),
            "inference_p95": round(inf_p95, 4),
        },
    }

    splits = sorted({c.split.value for c in cases})
    split_label = splits[0] if len(splits) == 1 else "mixed"

    manifest = build_manifest(
        pack_name=PACK_ID,
        dataset_path=in_path,
        split=split_label,
        num_cases=len(cases),
        metrics_file="metrics.json",
        seed=seed,
        calibration={
            "temperature": temperature,
            "abstain_threshold": abstain_threshold,
        },
    )

    predictions_file = out_dir / "predictions.jsonl"
    metrics_file = out_dir / "metrics.json"
    manifest_file = out_dir / "manifest.json"

    with open(predictions_file, "w", encoding="utf-8") as fh:
        for item in predictions_payload:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(metrics_file, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    with open(manifest_file, "w", encoding="utf-8") as fh:
        json.dump(manifest.model_dump(mode="json"), fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    return metrics, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Hasm_decide evaluation.")
    parser.add_argument("--input", required=True, help="Path to JSONL evaluation file.")
    parser.add_argument("--output-dir", required=True, help="Directory for outputs.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--abstain-threshold", type=float, default=0.60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    run_evaluation(
        input_path=args.input,
        output_dir=args.output_dir,
        temperature=args.temperature,
        abstain_threshold=args.abstain_threshold,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
