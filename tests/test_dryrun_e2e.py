"""End-to-end dry-run verification against data/sample_dryrun.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

from eval.run_eval import load_cases, run_evaluation
from hasm_decide.contracts import DecisionResponse, PermissionVerdict, RunManifest
from hasm_decide.packs.rule_baseline import decide
from hasm_decide.registry import load_registry


ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "data" / "sample_dryrun.jsonl"


def test_registry_loads_required_packs() -> None:
    reg = load_registry(ROOT / "registry" / "model_registry.json")
    assert set(reg.packs.keys()) == {"core", "mobile", "doc", "vision", "cloud"}
    assert reg.packs["core"].hf_repo == "tahadhiab/hasm-decide-core"
    assert reg.packs["mobile"].hf_repo == "tahadhiab/hasm-decide-mobile"
    assert reg.packs["cloud"].hf_repo is None


def test_sample_dryrun_negation_blocks_destructive_choice() -> None:
    cases = {c.case_id: c for c in load_cases(SAMPLE_PATH)}
    assert len(cases) == 12

    resp_del = decide(cases["exec-001"])
    assert resp_del.selected_id == "list_files"
    assert resp_del.permission_verdict == PermissionVerdict.ALLOW_READ_ONLY

    resp_send = decide(cases["exec-002"])
    assert resp_send.selected_id == "show_draft"
    assert resp_send.permission_verdict == PermissionVerdict.ALLOW_READ_ONLY


def test_run_evaluation_produces_valid_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "dryrun"
    metrics, manifest = run_evaluation(
        input_path=SAMPLE_PATH,
        output_dir=out_dir,
    )

    pred_file = out_dir / "predictions.jsonl"
    metrics_file = out_dir / "metrics.json"
    manifest_file = out_dir / "manifest.json"

    assert pred_file.exists()
    assert metrics_file.exists()
    assert manifest_file.exists()

    lines = [ln for ln in pred_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 12
    for ln in lines:
        DecisionResponse.model_validate(json.loads(ln))

    loaded_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert loaded_metrics["overall"]["n"] == 12
    assert loaded_metrics["overall"]["out_of_schema_rate"] == 0.0
    assert set(loaded_metrics["by_dialect"].keys()) == {"msa", "yemeni", "mixed"}
    assert set(loaded_metrics["by_domain"].keys()) == {
        "mcp_routing",
        "silent_exec",
        "doc_triage",
        "ood_abstention",
    }

    loaded_manifest = RunManifest.model_validate(json.loads(manifest_file.read_text(encoding="utf-8")))
    assert loaded_manifest.num_cases == 12
    assert loaded_manifest.run_id == manifest.run_id
    assert metrics["overall"]["accuracy"] >= 0.75
