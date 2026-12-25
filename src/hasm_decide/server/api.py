"""FastAPI local inference server for Hasm_decide (optional server extra)."""

from __future__ import annotations

from typing import Any, Callable, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from hasm_decide.contracts import (
    CandidateOption,
    DecisionCase,
    DecisionResponse,
    Modalities,
    SplitType,
    StatePayload,
    TaskType,
    compute_state_version,
)
from hasm_decide.packs.rule_baseline import PACK_ID as RULE_PACK_ID
from hasm_decide.packs.rule_baseline import decide as rule_decide

MAX_CANDIDATES = 32
MAX_TEXT_CHARS = 8192
SCHEMA_VERSION = "1.0.0"


class DecideRequest(BaseModel):
    """Lightweight decision request envelope enforcing privacy and size limits."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = "req-001"
    state_version: Optional[str] = None
    raw_text: str
    normalized_text: Optional[str] = None
    criterion: str
    candidates: list[CandidateOption]
    modalities: Modalities = Field(default_factory=Modalities)
    task_type: TaskType = TaskType.choice

    @field_validator("raw_text")
    @classmethod
    def check_text_length(cls, value: str) -> str:
        if len(value) > MAX_TEXT_CHARS:
            raise ValueError(f"raw_text exceeds max length {MAX_TEXT_CHARS}")
        return value

    @field_validator("candidates")
    @classmethod
    def check_candidates(cls, value: list[CandidateOption]) -> list[CandidateOption]:
        if len(value) < 2:
            raise ValueError("candidates must contain at least 2 options")
        if len(value) > MAX_CANDIDATES:
            raise ValueError(f"candidates exceeds max count {MAX_CANDIDATES}")
        return value

    def to_decision_case(self) -> DecisionCase:
        norm = self.normalized_text if self.normalized_text is not None else self.raw_text
        sv = self.state_version or compute_state_version(self.raw_text, norm, self.modalities)
        return DecisionCase(
            case_id=self.case_id,
            group_id=f"live-{self.case_id}",
            split=SplitType.test,
            domain="live_api",
            language="ar",
            dialect="mixed",
            source="local_api",
            license="Apache-2.0",
            task_type=self.task_type,
            state=StatePayload(
                state_version=sv,
                raw_text=self.raw_text,
                normalized_text=norm,
                modalities=self.modalities,
            ),
            criterion=self.criterion,
            candidates=self.candidates,
        )


def handle_decide(
    payload: DecideRequest | DecisionCase,
    *,
    decide_fn: Callable[[DecisionCase], DecisionResponse] = rule_decide,
) -> DecisionResponse:
    """Pure-Python decision handler shared by FastAPI and tests (never logs raw_text)."""
    case = payload.to_decision_case() if isinstance(payload, DecideRequest) else payload
    if len(case.candidates) > MAX_CANDIDATES:
        raise ValueError(f"candidates exceeds max count {MAX_CANDIDATES}")
    if len(case.state.raw_text) > MAX_TEXT_CHARS:
        raise ValueError(f"raw_text exceeds max length {MAX_TEXT_CHARS}")
    response = decide_fn(case)
    return DecisionResponse.model_validate(response.model_dump())


def create_app(
    *,
    pack_name: str = RULE_PACK_ID,
    calibration_loaded: bool = False,
    decide_fn: Callable[[DecisionCase], DecisionResponse] = rule_decide,
) -> Any:
    """Create FastAPI application lazily so core package never requires fastapi."""
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="Hasm_decide Local API", version=SCHEMA_VERSION)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "pack_used": pack_name,
            "schema_version": SCHEMA_VERSION,
            "calibration_loaded": calibration_loaded,
        }

    @app.post("/v1/decide", response_model=DecisionResponse)
    def decide_endpoint(req: DecideRequest) -> DecisionResponse:
        try:
            return handle_decide(req, decide_fn=decide_fn)
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail={"error": {"code": "VALIDATION_ERROR", "message": str(exc)}},
            ) from exc

    return app
