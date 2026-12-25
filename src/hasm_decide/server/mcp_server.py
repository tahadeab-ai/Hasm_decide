"""MCP tool schemas and pure-Python handlers for Fullstack_Chat_MCP integration."""

from __future__ import annotations

from typing import Any, Callable

from hasm_decide.contracts import CandidateOption, DecisionCase, DecisionResponse
from hasm_decide.integrations.silent_exec_gate import check_silent_exec_gate
from hasm_decide.packs.rule_baseline import decide as rule_decide
from hasm_decide.server.api import DecideRequest, handle_decide

MCP_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "hasm_decide_route",
        "description": (
            "Run calibrated Arabic-first semantic routing over supplied candidate options. "
            "Returns probabilities, abstention status, and deterministic permission_verdict."
        ),
        "inputSchema": {
            "type": "object",
            "required": ["raw_text", "criterion", "candidates"],
            "properties": {
                "case_id": {"type": "string"},
                "raw_text": {"type": "string"},
                "criterion": {"type": "string"},
                "candidates": {"type": "array", "minItems": 2, "maxItems": 32},
                "state_version": {"type": "string"},
            },
        },
    },
    {
        "name": "hasm_check_execution_gate",
        "description": (
            "Deterministically verify state_version and RiskTier for a chosen action. "
            "Returns EXECUTE, DRY_RUN, CONFIRM, or BLOCK. Confidence cannot bypass risk tiers."
        ),
        "inputSchema": {
            "type": "object",
            "required": [
                "selected_id",
                "abstained",
                "candidates",
                "expected_state_version",
                "actual_state_version",
            ],
            "properties": {
                "selected_id": {"type": "string"},
                "abstained": {"type": "boolean"},
                "candidates": {"type": "array", "minItems": 1},
                "expected_state_version": {"type": "string"},
                "actual_state_version": {"type": "string"},
            },
        },
    },
]


def tool_hasm_decide_route(
    arguments: dict[str, Any],
    *,
    decide_fn: Callable[[DecisionCase], DecisionResponse] = rule_decide,
) -> dict[str, Any]:
    """Pure-Python handler for MCP tool `hasm_decide_route`."""
    req = DecideRequest.model_validate(arguments)
    resp = handle_decide(req, decide_fn=decide_fn)
    return resp.model_dump(mode="json")


def tool_hasm_check_execution_gate(arguments: dict[str, Any]) -> dict[str, Any]:
    """Pure-Python handler for MCP tool `hasm_check_execution_gate`."""
    cands = [CandidateOption.model_validate(c) for c in arguments["candidates"]]
    decision = check_silent_exec_gate(
        selected_id=str(arguments["selected_id"]),
        abstained=bool(arguments["abstained"]),
        candidates=cands,
        expected_state_version=str(arguments["expected_state_version"]),
        actual_state_version=str(arguments["actual_state_version"]),
    )
    return decision.model_dump(mode="json")
