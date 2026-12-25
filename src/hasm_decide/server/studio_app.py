"""Local 3-tab Gradio Studio app for Hasm_decide (optional `gradio` dependency)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hasm_decide.contracts import (
    CandidateOption,
    DecisionCase,
    RiskTier,
    SplitType,
    StatePayload,
    compute_state_version,
)
from hasm_decide.integrations.silent_exec_gate import check_silent_exec_gate
from hasm_decide.packs.rule_baseline import decide as rule_decide


def _load_optional_pack(pack_dir: str | None) -> tuple[Any, str]:
    if pack_dir and Path(pack_dir).exists():
        from hasm_decide.packs.core_onnx import OnnxDecisionPack

        p = OnnxDecisionPack(pack_dir)
        return p.decide, p.pack_name
    return rule_decide, "hasm-rule-baseline:v0.0.1 (fallback)"


def _parse_candidates(raw: str) -> list[CandidateOption]:
    out: list[CandidateOption] = []
    for line in (raw or "").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split("|")]
        cid = parts[0]
        label = parts[1] if len(parts) > 1 else cid
        tier = RiskTier(int(parts[2])) if len(parts) > 2 and parts[2].isdigit() else RiskTier.READ_ONLY
        out.append(CandidateOption(id=cid, label=label, risk_tier=tier))
    return out


def launch_studio(*, mobile_dir: str | None = None, core_dir: str | None = None, port: int = 7860) -> None:
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Gradio is not installed. Run: pip install gradio") from exc

    mob_fn, mob_name = _load_optional_pack(mobile_dir)
    core_fn, core_name = _load_optional_pack(core_dir)

    def _run(fn: Any, label: str, text: str, crit: str, cands_raw: str) -> dict[str, Any]:
        cands = _parse_candidates(cands_raw)
        if len(cands) < 2:
            return {"error": "Provide at least 2 candidates (id | label | risk_tier 0-3)."}
        sv = compute_state_version(text, text)
        case = DecisionCase(
            case_id="studio",
            group_id="studio",
            split=SplitType.test,
            domain="studio",
            language="ar",
            dialect="mixed",
            source="studio",
            license="Apache-2.0",
            state=StatePayload(state_version=sv, raw_text=text, normalized_text=text),
            criterion=crit,
            candidates=cands,
        )
        resp = fn(case)
        gate = check_silent_exec_gate(
            selected_id=resp.selected_id,
            abstained=resp.abstained,
            candidates=cands,
            expected_state_version=sv,
            actual_state_version=sv,
        )
        return {"pack": label, "decision": resp.model_dump(mode="json"), "silent_exec_gate": gate.model_dump(mode="json")}

    default_text = "لا تحذف ملفات ٢٠٢٦، بس اعرض القائمة"
    default_crit = "حدد الإجراء الآمن المطابق لطلب المستخدم مع احترام النفي"
    default_cands = "list_files | اعرض قائمة الملفات فقط | 0\ndelete_files | حذف الملفات نهائيا | 3"

    with gr.Blocks(title="Hasm_decide Studio") as demo:
        gr.Markdown("# Hasm_decide Local Studio\nArabic/Yemeni calibrated decisions + deterministic `silent-exec` gate.")
        with gr.Tab(f"Mobile ({mob_name})"):
            t1 = gr.Textbox(value=default_text, label="State")
            c1 = gr.Textbox(value=default_crit, label="Criterion")
            o1 = gr.Textbox(value=default_cands, lines=4, label="Candidates (id | label | risk_tier)")
            r1 = gr.JSON(label="Output")
            gr.Button("Run Mobile").click(lambda t, c, o: _run(mob_fn, mob_name, t, c, o), [t1, c1, o1], r1)
        with gr.Tab(f"Core ({core_name})"):
            t2 = gr.Textbox(value=default_text, label="State")
            c2 = gr.Textbox(value=default_crit, label="Criterion")
            o2 = gr.Textbox(value=default_cands, lines=4, label="Candidates (id | label | risk_tier)")
            r2 = gr.JSON(label="Output")
            gr.Button("Run Core").click(lambda t, c, o: _run(core_fn, core_name, t, c, o), [t2, c2, o2], r2)
        with gr.Tab("Side-by-Side & silent-exec Gate"):
            t3 = gr.Textbox(value=default_text, label="State")
            c3 = gr.Textbox(value=default_crit, label="Criterion")
            o3 = gr.Textbox(value=default_cands, lines=4, label="Candidates (id | label | risk_tier)")
            rm, rc = gr.JSON(label="Mobile"), gr.JSON(label="Core")
            gr.Button("Compare Both").click(
                lambda t, c, o: (_run(mob_fn, mob_name, t, c, o), _run(core_fn, core_name, t, c, o)),
                [t3, c3, o3],
                [rm, rc],
            )
    demo.launch(server_name="127.0.0.1", server_port=port)
