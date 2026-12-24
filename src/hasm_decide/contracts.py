"""Strict Pydantic v2 data contracts for Hasm_decide."""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ABSTENTION_IDS = frozenset({"REVIEW", "NO_MATCH"})


class TaskType(str, Enum):
    choice = "choice"
    noul = "noul"
    score = "score"


class SplitType(str, Enum):
    train = "train"
    dev = "dev"
    calibration = "calibration"
    test = "test"


class RiskTier(int, Enum):
    READ_ONLY = 0
    REVERSIBLE = 1
    MUTATING = 2
    DESTRUCTIVE = 3


class PermissionVerdict(str, Enum):
    ALLOW_READ_ONLY = "ALLOW_READ_ONLY"
    ALLOW_DRY_RUN_ONLY = "ALLOW_DRY_RUN_ONLY"
    REQUIRE_EXPLICIT_APPROVAL = "REQUIRE_EXPLICIT_APPROVAL"
    BLOCK_DESTRUCTIVE = "BLOCK_DESTRUCTIVE"
    ABSTAIN_REVIEW = "ABSTAIN_REVIEW"


class Modalities(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: Optional[dict[str, Any]] = None
    vision_detections: list[dict[str, Any]] = Field(default_factory=list)
    ui_tree: Optional[dict[str, Any]] = None


def compute_state_version(
    raw_text: str,
    normalized_text: str,
    modalities: Modalities | dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic SHA-256 digest for a state payload."""
    if isinstance(modalities, Modalities):
        mod_dict: dict[str, Any] = modalities.model_dump(mode="json")
    elif isinstance(modalities, dict):
        mod_dict = modalities
    else:
        mod_dict = Modalities().model_dump(mode="json")

    canonical = json.dumps(
        {
            "raw_text": raw_text,
            "normalized_text": normalized_text,
            "modalities": mod_dict,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


class StatePayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state_version: str
    raw_text: str
    normalized_text: str
    modalities: Modalities = Field(default_factory=Modalities)

    @field_validator("state_version")
    @classmethod
    def validate_state_version_non_empty(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("state_version must be a non-empty string")
        return value


class CandidateOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    risk_tier: RiskTier = RiskTier.READ_ONLY


class DecisionCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    group_id: str
    split: SplitType
    domain: str
    language: str
    dialect: str
    source: str
    license: str
    task_type: TaskType = TaskType.choice
    state: StatePayload
    criterion: str
    candidates: list[CandidateOption]
    gold_id: Optional[str] = None
    is_ood: bool = False
    tags: list[str] = Field(default_factory=list)

    @field_validator("candidates")
    @classmethod
    def validate_candidates(cls, value: list[CandidateOption]) -> list[CandidateOption]:
        if len(value) < 2:
            raise ValueError("candidates must contain at least 2 options")
        ids = [opt.id for opt in value]
        if len(ids) != len(set(ids)):
            raise ValueError("candidate ids must be unique")
        return value

    @model_validator(mode="after")
    def validate_gold_id(self) -> "DecisionCase":
        if self.gold_id is not None:
            candidate_ids = {opt.id for opt in self.candidates}
            if self.gold_id not in candidate_ids and self.gold_id not in ABSTENTION_IDS:
                raise ValueError(
                    f"gold_id {self.gold_id!r} must match a candidate id or be one of {sorted(ABSTENTION_IDS)}"
                )
        return self


class TimingMs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preprocess: float
    inference: float


class DecisionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    state_version: str
    selected_id: str
    abstained: bool
    abstain_reason: Optional[str] = None
    probabilities: dict[str, float]
    permission_verdict: PermissionVerdict
    pack_used: str
    timing_ms: TimingMs

    @field_validator("probabilities")
    @classmethod
    def validate_probabilities(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("probabilities must not be empty")
        for key, prob in value.items():
            if not (0.0 <= prob <= 1.0):
                raise ValueError(
                    f"probability for {key!r} must be in [0.0, 1.0], got {prob}"
                )
        total = sum(value.values())
        if abs(total - 1.0) > 1e-4:
            raise ValueError(f"probabilities must sum to 1.0 within 1e-4, got {total}")
        return value

    @model_validator(mode="after")
    def validate_selected_id(self) -> "DecisionResponse":
        if (
            self.selected_id not in self.probabilities
            and self.selected_id not in ABSTENTION_IDS
        ):
            raise ValueError(
                f"selected_id {self.selected_id!r} must exist in probabilities keys or be one of {sorted(ABSTENTION_IDS)}"
            )
        return self


class RunManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0.0"
    run_id: str
    timestamp_utc: str
    git_sha: str
    git_dirty: bool
    pack_name: str
    hf_repo: Optional[str] = None
    hf_revision: Optional[str] = None
    dataset_path: str
    dataset_sha256: str
    split: str
    num_cases: int
    python_version: str
    packages: dict[str, str]
    hardware: str
    precision: str
    seed: int
    calibration: dict[str, float]
    metrics_file: str
