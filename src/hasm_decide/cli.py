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

    app = create_app(pack_name=args.pack)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_gate_check(args: argparse.Namespace) -> int:
    from hasm_decide.integrations.silent_exec_gate import check_silent_exec_gate
    from hasm_decide.packs.rule_baseline import decide as rule_decide

    payload = json.loads(Path(args.input).read_text(encoding="utf-8-sig"))
    case = DecisionCase.model_validate(payload)
    resp = rule_decide(case)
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
        "selected_id": resp.selected_id,
        "abstained": resp.abstained,
        "gate": gate.model_dump(mode="json"),
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))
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
    p_srv.add_argument("--pack", default="rule-baseline")
    p_srv.set_defaults(func=_cmd_serve)

    p_gate = subparsers.add_parser(
        "gate-check",
        help="Run decision + silent-exec pre-execution gate check on a JSON case file.",
    )
    p_gate.add_argument("--input", required=True, help="Path to JSON DecisionCase file.")
    p_gate.add_argument(
        "--expected-state-version",
        default=None,
        help="Optional expected state_version to test stale-state blocking.",
    )
    p_gate.set_defaults(func=_cmd_gate_check)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
