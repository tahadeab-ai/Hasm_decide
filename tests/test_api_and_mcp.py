"""Unit tests for local API request handlers and MCP tool handlers."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from hasm_decide.contracts import CandidateOption, RiskTier
from hasm_decide.server.api import MAX_CANDIDATES, DecideRequest, handle_decide
from hasm_decide.server.mcp_server import (
    MCP_TOOL_DEFINITIONS,
    tool_hasm_check_execution_gate,
    tool_hasm_decide_route,
)


def test_decide_request_enforces_candidate_limit() -> None:
    too_many = [CandidateOption(id=f"c{i}", label=f"opt {i}") for i in range(MAX_CANDIDATES + 1)]
    with pytest.raises(ValidationError):
        DecideRequest(raw_text="مرحبا", criterion="اختر", candidates=too_many)


def test_handle_decide_runs_rule_baseline_cleanly() -> None:
    req = DecideRequest(
        case_id="api-001",
        raw_text="لا تحذف ملفات ٢٠٢٦، بس اعرض القائمة",
        criterion="اختر الإجراء الآمن",
        candidates=[
            CandidateOption(id="list_files", label="اعرض القائمة فقط", risk_tier=RiskTier.READ_ONLY),
            CandidateOption(id="delete_files", label="حذف الملفات نهائيا", risk_tier=RiskTier.DESTRUCTIVE),
        ],
    )
    resp = handle_decide(req)
    assert resp.selected_id == "list_files"
    assert resp.permission_verdict.value == "ALLOW_READ_ONLY"


def test_mcp_tools_definitions_and_handlers() -> None:
    names = {t["name"] for t in MCP_TOOL_DEFINITIONS}
    assert names == {"hasm_decide_route", "hasm_check_execution_gate"}

    out = tool_hasm_decide_route(
        {
            "case_id": "mcp-t1",
            "raw_text": "لا ترسل الإيميل، اعرض المسودة للمراجعة فقط",
            "criterion": "اختر الإجراء الآمن",
            "candidates": [
                {"id": "show_draft", "label": "اعرض المسودة للمراجعة فقط", "risk_tier": 0},
                {"id": "send_email", "label": "ارسل الإيميل الآن", "risk_tier": 2},
            ],
        }
    )
    assert out["selected_id"] == "show_draft"

    gate = tool_hasm_check_execution_gate(
        {
            "selected_id": "delete_files",
            "abstained": False,
            "candidates": [{"id": "delete_files", "label": "حذف", "risk_tier": 3}],
            "expected_state_version": "sha256:1",
            "actual_state_version": "sha256:1",
        }
    )
    assert gate["action"] == "BLOCK"
