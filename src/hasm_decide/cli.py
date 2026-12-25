"""Command-line interface for Hasm_decide (stdlib argparse)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hasm_decide.contracts import DecisionCase, DecisionResponse, RunManifest
from hasm_decide.registry import load_registry


def _repo_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "pyproject.toml").exists():
        return cwd
    return Path(__file__).resolve().parents[2]


def _cmd_export_schemas(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    schema_map = {
        "unified_state.schema.json": DecisionCase.model_json_schema(),
        "decision_response.schema.json": DecisionResponse.model_json_schema(),
        "manifest.schema.json": RunManifest.model_json_schema(),
    }

    for filename, schema in schema_map.items():
        target = out_dir / filename
        with open(target, "w", encoding="utf-8") as fh:
            json.dump(schema, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
        print(f"Exported {target.as_posix()}")

    return 0


def _cmd_registry(args: argparse.Namespace) -> int:
    reg = load_registry(args.path)
    print(
        f"Registry valid: project={reg.project}, version={reg.registry_version}, "
        f"packs={len(reg.packs)}"
    )
    for name, pack in reg.packs.items():
        repo_label = pack.hf_repo if pack.hf_repo is not None else "null"
        print(
            f"  - {name}: hf_repo={repo_label}, license={pack.license}, "
            f"standalone={pack.standalone}, status={pack.status}"
        )
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    count = 0
    errors: list[str] = []

    with open(input_path, "r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                DecisionCase.model_validate(payload)
                count += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Line {line_no}: {exc}")

    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        print(f"Validation FAILED: {len(errors)} error(s) in {input_path}", file=sys.stderr)
        return 1

    print(f"Validation OK: {count} valid DecisionCase record(s) in {input_path.as_posix()}")
    return 0


def _cmd_dryrun(args: argparse.Namespace) -> int:
    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from eval.run_eval import run_evaluation

    metrics, manifest = run_evaluation(
        input_path=args.input,
        output_dir=args.output_dir,
        temperature=args.temperature,
        abstain_threshold=args.abstain_threshold,
        seed=args.seed,
    )
    print(
        f"Dry-run OK: run_id={manifest.run_id}, n={metrics['overall']['n']}, "
        f"accuracy={metrics['overall']['accuracy']:.4f}, "
        f"macro_f1={metrics['overall']['macro_f1']:.4f}, "
        f"ece={metrics['overall']['ece']:.4f}, "
        f"out_of_schema_rate={metrics['overall']['out_of_schema_rate']:.4f}"
    )
    print(f"Outputs written to {Path(args.output_dir).as_posix()}")
    return 0


def _load_decide_fn(pack: str, pack_dir: str | None):
    if pack == "onnx":
        if not pack_dir:
            raise ValueError("--pack-dir is required when --pack onnx is selected")
        from hasm_decide.packs.core_onnx import OnnxDecisionPack

        onnx_pack = OnnxDecisionPack(pack_dir)
        return onnx_pack.decide, onnx_pack.pack_name, True
    from hasm_decide.packs.rule_baseline import PACK_ID as RULE_PACK_ID
    from hasm_decide.packs.rule_baseline import decide as rule_decide

    return rule_decide, RULE_PACK_ID, False


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError as exc:
        print(
            "Server dependencies not installed. Install with: pip install -e '.[server]'",
            file=sys.stderr,
        )
        raise SystemExit(1) from exc

    from hasm_decide.server.api import create_app

    decide_fn, pack_name, cal_loaded = _load_decide_fn(args.pack, args.pack_dir)
    app = create_app(pack_name=pack_name, calibration_loaded=cal_loaded, decide_fn=decide_fn)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_gate_check(args: argparse.Namespace) -> int:
    from hasm_decide.integrations.silent_exec_gate import check_silent_exec_gate

    decide_fn, _, _ = _load_decide_fn(args.pack, args.pack_dir)
    payload = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
    case = DecisionCase.model_validate(payload)
    resp = decide_fn(case)
    expected_sv = args.expected_state_version or case.state.state_version
    gate = check_silent_exec_gate(
        selected_id=resp.selected_id,
        abstained=resp.abstained,
        candidates=case.candidates,
        expected_state_version=expected_sv,
        actual_state_version=case.state.state_version,
    )
    output = {
        "case_id": case.case_id,
        "pack_used": resp.pack_used,
        "selected_id": resp.selected_id,
        "abstained": resp.abstained,
        "gate": gate.model_dump(mode="json"),
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


def _cmd_studio(args: argparse.Namespace) -> int:
    from hasm_decide.server.studio_app import launch_studio

    try:
        launch_studio(mobile_dir=args.mobile_dir, core_dir=args.core_dir, port=args.port)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


def _cmd_pull(args: argparse.Namespace) -> int:
    from huggingface_hub import snapshot_download

    reg = load_registry(args.registry)
    if args.pack not in reg.packs:
        print(f"Unknown pack {args.pack!r}. Available: {sorted(reg.packs.keys())}", file=sys.stderr)
        return 1
    entry = reg.packs[args.pack]
    if not entry.hf_repo:
        print(f"Pack {args.pack!r} has no Hugging Face repo configured.", file=sys.stderr)
        return 1
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=entry.hf_repo,
        revision=args.revision,
        local_dir=str(dest),
    )
    print(f"Pulled {entry.hf_repo} -> {path}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    import os
    import platform
    import time
    from collections import defaultdict

    import numpy as np

    root = _repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from eval.metrics import compute_slice_metrics
    from eval.run_eval import load_cases
    from hasm_decide.packs.core_onnx import OnnxDecisionPack

    pack_dir = Path(args.pack_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pack = OnnxDecisionPack(pack_dir, onnx_filename=args.onnx_file)
    cases = load_cases(args.input)

    pre_ms: list[float] = []
    inf_ms: list[float] = []
    opt_lat: dict[str, list[float]] = defaultdict(list)
    records: list[dict[str, object]] = []
    preds_out: list[dict[str, object]] = []
    cold_ms = 0.0

    for i, c in enumerate(cases):
        resp = pack.decide(c)
        if i == 0:
            cold_ms = resp.timing_ms.preprocess + resp.timing_ms.inference
        else:
            pre_ms.append(resp.timing_ms.preprocess)
            inf_ms.append(resp.timing_ms.inference)
            if len(c.candidates) in (2, 5, 10):
                opt_lat[f"opt_{len(c.candidates)}"].append(resp.timing_ms.inference)
        records.append(
            {
                "case_id": c.case_id,
                "group_id": c.group_id,
                "dialect": c.dialect,
                "domain": c.domain,
                "is_ood": c.is_ood,
                "tags": list(c.tags),
                "gold_id": c.gold_id,
                "selected_id": resp.selected_id,
                "abstained": resp.abstained,
                "probabilities": resp.probabilities,
                "schema_error": False,
            }
        )
        preds_out.append(resp.model_dump(mode="json"))

    rss_mb = 0.0
    try:
        import psutil

        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 2)
    except Exception:
        rss_mb = 0.0

    onnx_size_mb = round(pack.onnx_path.stat().st_size / (1024**2), 2)
    total_pack_mb = round(
        sum(f.stat().st_size for f in pack_dir.rglob("*") if f.is_file()) / (1024**2), 2
    )

    def _p(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"p50": 0.0, "p95": 0.0}
        arr = np.array(vals, dtype=np.float64)
        return {"p50": round(float(np.percentile(arr, 50)), 4), "p95": round(float(np.percentile(arr, 95)), 4)}

    report = {
        "pack_name": pack.pack_name,
        "pack_dir": pack_dir.as_posix(),
        "hardware": f"cpu ({platform.processor() or platform.machine()}, {platform.system()})",
        "onnx_size_mb": onnx_size_mb,
        "total_pack_size_mb": total_pack_mb,
        "peak_rss_mb": rss_mb,
        "timing_ms": {
            "cold_first_call_ms": round(cold_ms, 4),
            "preprocess": _p(pre_ms),
            "inference": _p(inf_ms),
            "by_option_count": {k: _p(v) for k, v in sorted(opt_lat.items())},
        },
        "metrics": compute_slice_metrics(records),
        "by_dialect": {
            d: compute_slice_metrics([r for r in records if r["dialect"] == d])
            for d in ("msa", "yemeni", "mixed")
            if any(r["dialect"] == d for r in records)
        },
        "by_domain": {
            d: compute_slice_metrics([r for r in records if r["domain"] == d])
            for d in ("mcp_routing", "silent_exec", "doc_triage", "ood_abstention")
            if any(r["domain"] == d for r in records)
        },
    }
    (out_dir / "cpu_bench.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as fh:
        for row in preds_out:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hasm-decide",
        description="Hasm_decide Phase 0 CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_export = subparsers.add_parser(
        "export-schemas",
        help="Export JSON Schemas from Pydantic contracts.",
    )
    p_export.add_argument(
        "--output-dir",
        default="schemas",
        help="Target directory for exported JSON Schema files (default: schemas).",
    )
    p_export.set_defaults(func=_cmd_export_schemas)

    p_reg = subparsers.add_parser(
        "registry",
        help="Validate and display registry/model_registry.json.",
    )
    p_reg.add_argument(
        "--path",
        default=None,
        help="Optional path to a model_registry.json file.",
    )
    p_reg.set_defaults(func=_cmd_registry)

    p_val = subparsers.add_parser(
        "validate",
        help="Validate a JSONL dataset against DecisionCase contract.",
    )
    p_val.add_argument("input", help="Path to JSONL file.")
    p_val.set_defaults(func=_cmd_validate)

    p_dry = subparsers.add_parser(
        "dryrun",
        help="Run the Phase 0 deterministic Arabic baseline evaluation.",
    )
    p_dry.add_argument("--input", required=True, help="Path to JSONL evaluation file.")
    p_dry.add_argument("--output-dir", required=True, help="Directory for outputs.")
    p_dry.add_argument("--temperature", type=float, default=1.0)
    p_dry.add_argument("--abstain-threshold", type=float, default=0.60)
    p_dry.add_argument("--seed", type=int, default=42)
    p_dry.set_defaults(func=_cmd_dryrun)

    p_srv = subparsers.add_parser(
        "serve",
        help="Start local FastAPI inference server.",
    )
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--pack", choices=["rule-baseline", "onnx"], default="rule-baseline")
    p_srv.add_argument("--pack-dir", default=None)
    p_srv.set_defaults(func=_cmd_serve)

    p_gate = subparsers.add_parser(
        "gate-check",
        help="Run decision + silent-exec pre-execution gate check on a JSON case file.",
    )
    p_gate.add_argument("--input", required=True, help="Path to JSON DecisionCase file.")
    p_gate.add_argument("--pack", choices=["rule-baseline", "onnx"], default="rule-baseline")
    p_gate.add_argument("--pack-dir", default=None)
    p_gate.add_argument(
        "--expected-state-version",
        default=None,
        help="Optional expected state_version to test stale-state blocking.",
    )
    p_gate.set_defaults(func=_cmd_gate_check)

    p_pull = subparsers.add_parser(
        "pull",
        help="Download a standalone pack from Hugging Face via model_registry.json.",
    )
    p_pull.add_argument("pack", choices=["core", "mobile"])
    p_pull.add_argument("--dest", required=True)
    p_pull.add_argument("--revision", default=None)
    p_pull.add_argument("--registry", default=None)
    p_pull.set_defaults(func=_cmd_pull)

    p_bench = subparsers.add_parser(
        "bench",
        help="Benchmark a local ONNX pack on CPU (latency, size, RSS, accuracy).",
    )
    p_bench.add_argument("--pack-dir", required=True)
    p_bench.add_argument("--input", default="data/hasm_eval_ar_v01.jsonl")
    p_bench.add_argument("--output-dir", required=True)
    p_bench.add_argument("--onnx-file", default="model_int8.onnx")
    p_bench.set_defaults(func=_cmd_bench)

    p_studio = subparsers.add_parser(
        "studio",
        help="Launch local 3-tab Gradio Studio UI.",
    )
    p_studio.add_argument("--mobile-dir", default=None)
    p_studio.add_argument("--core-dir", default=None)
    p_studio.add_argument("--port", type=int, default=7860)
    p_studio.set_defaults(func=_cmd_studio)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
