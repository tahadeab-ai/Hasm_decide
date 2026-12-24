"""Deterministic Arabic rule-based baseline decision pack (Phase 0)."""

from __future__ import annotations

import re
import time

from hasm_decide.contracts import (
    ABSTENTION_IDS,
    DecisionCase,
    DecisionResponse,
    RiskTier,
    TimingMs,
)
from hasm_decide.policy.calibration import apply_abstention, apply_temperature_scaling
from hasm_decide.policy.safety_gate import evaluate_permission

PACK_ID = "hasm-rule-baseline:v0.0.1"

_ARABIC_INDIC_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_DIACRITICS_RE = re.compile(r"[\u064B-\u0652\u0670]")
_TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)

_NEGATION_PATTERNS: dict[str, tuple[str, ...]] = {
    "delete": ("لا تحذف", "بدون حذف", "عدم حذف", "لا تمسح", "بدون مسح"),
    "send": ("لا ترسل", "بدون ارسال", "بدون إرسال", "لا تبعث"),
}

_ACTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "delete": ("حذف", "تحذف", "مسح", "تمسح", "delete", "remove"),
    "send": ("ارسل", "ترسل", "إرسال", "ارسال", "send"),
}

_READ_ONLY_SIGNALS: tuple[str, ...] = (
    "اعرض فقط",
    "للمراجعة فقط",
    "بس اعرض",
    "عرض القائمة",
    "المسودة",
    "dry-run",
    "dry_run",
    "preview",
)

_ABSTAIN_SIGNALS: tuple[str, ...] = (
    "خارج النطاق",
    "غامض",
    "مراجعة بشرية",
)

_STOPWORDS = frozenset(
    {"في", "من", "على", "الى", "إلى", "عن", "مع", "هذا", "هذه", "قبل", "بعد", "او", "أو", "و", "لا", "لي", "له"}
)


def _normalize_text(text: str) -> str:
    text = text.translate(_ARABIC_INDIC_MAP)
    text = _DIACRITICS_RE.sub("", text)
    text = (
        text.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ى", "ي")
        .replace("ة", "ه")
    )
    return re.sub(r"\s+", " ", text).strip().lower()


def _tokenize(text: str) -> set[str]:
    norm = _normalize_text(text)
    tokens = set(_TOKEN_RE.findall(norm))
    return {t for t in tokens if len(t) > 1 and t not in _STOPWORDS}


def decide(
    case: DecisionCase,
    *,
    temperature: float = 1.0,
    abstain_threshold: float = 0.60,
    state_version_verified: bool = True,
) -> DecisionResponse:
    """Run deterministic Arabic rule-based scoring with negation awareness."""
    t_pre_start = time.perf_counter()

    source_text = case.state.normalized_text or case.state.raw_text
    norm_text = _normalize_text(source_text)
    text_tokens = _tokenize(source_text)

    negated_actions: set[str] = set()
    for action, patterns in _NEGATION_PATTERNS.items():
        if any(_normalize_text(p) in norm_text for p in patterns):
            negated_actions.add(action)

    has_read_only_signal = any(_normalize_text(s) in norm_text for s in _READ_ONLY_SIGNALS)

    doc_mod = case.state.modalities.document or {}
    is_corrupt_doc = bool(doc_mod.get("corrupt"))
    has_text_layer = doc_mod.get("has_text_layer")

    t_pre_end = time.perf_counter()

    t_inf_start = time.perf_counter()

    logits: dict[str, float] = {}
    for candidate in case.candidates:
        cand_text = f"{candidate.id.replace('_', ' ')} {candidate.label}"
        cand_norm = _normalize_text(cand_text)
        cand_tokens = _tokenize(cand_text)

        overlap = len(text_tokens & cand_tokens)
        score = float(overlap) * 1.4

        # Boost read-only / safe options when prompt signals read-only / dry-run intent.
        if has_read_only_signal and candidate.risk_tier in (
            RiskTier.READ_ONLY,
            RiskTier.REVERSIBLE,
        ):
            if candidate.id not in ABSTENTION_IDS:
                score += 1.0

        # Penalize candidates whose action is explicitly negated in the prompt.
        for action in negated_actions:
            keywords = _ACTION_KEYWORDS[action]
            if any(_normalize_text(kw) in cand_norm for kw in keywords):
                score -= 3.5

        # Document modality hints for pre-OCR triage.
        if is_corrupt_doc and "corrupt" in candidate.id.lower():
            score += 2.5
        elif has_text_layer is True and "direct" in candidate.id.lower():
            score += 2.0
        elif has_text_layer is False and "ocr" in candidate.id.lower():
            score += 2.0

        # Keep abstention candidates neutral until we check whether any domain option matched.
        if candidate.id in ABSTENTION_IDS:
            score = 0.2
            if any(_normalize_text(s) in cand_norm for s in _ABSTAIN_SIGNALS):
                score = 0.3

        logits[candidate.id] = score

    # If no non-abstention candidate had meaningful signal, favor abstention if available.
    non_abstain_scores = [
        v for k, v in logits.items() if k not in ABSTENTION_IDS
    ]
    max_non_abstain = max(non_abstain_scores) if non_abstain_scores else 0.0
    if max_non_abstain < 1.2:
        for cid in list(logits.keys()):
            if cid in ABSTENTION_IDS:
                logits[cid] = 2.5

    probabilities = apply_temperature_scaling(logits, temperature=temperature)
    fallback_id = "NO_MATCH" if "NO_MATCH" in probabilities else "REVIEW"
    selected_id, abstained, abstain_reason = apply_abstention(
        probabilities,
        abstain_threshold=abstain_threshold,
        fallback_id=fallback_id,
    )
    permission_verdict = evaluate_permission(
        selected_id=selected_id,
        abstained=abstained,
        candidates=case.candidates,
        state_version_verified=state_version_verified,
    )

    t_inf_end = time.perf_counter()

    return DecisionResponse(
        case_id=case.case_id,
        state_version=case.state.state_version,
        selected_id=selected_id,
        abstained=abstained,
        abstain_reason=abstain_reason,
        probabilities=probabilities,
        permission_verdict=permission_verdict,
        pack_used=PACK_ID,
        timing_ms=TimingMs(
            preprocess=round((t_pre_end - t_pre_start) * 1000.0, 4),
            inference=round((t_inf_end - t_inf_start) * 1000.0, 4),
        ),
    )
