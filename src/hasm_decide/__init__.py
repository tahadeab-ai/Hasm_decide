"""Hasm_decide: Arabic-first, multimodal, calibrated decision system."""

from hasm_decide.contracts import (
    ABSTENTION_IDS,
    CandidateOption,
    DecisionCase,
    DecisionResponse,
    Modalities,
    PermissionVerdict,
    RiskTier,
    RunManifest,
    SplitType,
    StatePayload,
    TaskType,
    TimingMs,
    compute_state_version,
)
from hasm_decide.packs.rule_baseline import decide

__version__ = "0.0.1"

__all__ = [
    "__version__",
    "ABSTENTION_IDS",
    "CandidateOption",
    "DecisionCase",
    "DecisionResponse",
    "Modalities",
    "PermissionVerdict",
    "RiskTier",
    "RunManifest",
    "SplitType",
    "StatePayload",
    "TaskType",
    "TimingMs",
    "compute_state_version",
    "decide",
]
