"""Full typed parser for nomeda-lab/arabic-decision-benchmark (5,635 rows).

Schema verified directly against revision 7a574838ee8705d7d8fe9309ed480a0ba41196dd:
    id, task, family, domain, decision_type ('choice'|'noul'|'score'),
    state, question, question_lang, language,
    candidates: [{'label': str, 'definition': str}, ...],
    gold: str, source, license
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from hasm_decide.contracts import (
    CandidateOption,
    DecisionCase,
    SplitType,
    StatePayload,
    TaskType,
    compute_state_version,
)


def is_openjev_row(row: dict[str, Any]) -> bool:
    """Classify a benchmark row as translated Open-Jev vs native Arabic."""
    task = str(row.get("task", "")).lower()
    source = str(row.get("source", "")).lower()
    return task.startswith("openjev__") or "open-jev" in source or "openjev" in source


def parse_suite_b_row(row: dict[str, Any], index: int = 0) -> DecisionCase:
    """Convert a single Arabic Decision Benchmark row into a validated DecisionCase."""
    raw_type = str(row.get("decision_type", "choice")).strip().lower()
    if raw_type not in ("choice", "noul", "score"):
        raw_type = "choice"
    task_type = TaskType(raw_type)

    raw_cands = row.get("candidates") or []
    candidates: list[CandidateOption] = []
    seen_ids: set[str] = set()
    for c in raw_cands:
        if isinstance(c, dict):
            cid = str(c.get("label", "")).strip()
            label = str(c.get("definition", cid)).strip() or cid
        else:
            cid = str(c).strip()
            label = cid
        if not cid or cid in seen_ids:
            continue
        seen_ids.add(cid)
        candidates.append(CandidateOption(id=cid, label=label))

    if len(candidates) < 2 and task_type == TaskType.noul:
        candidates = [
            CandidateOption(id="false", label="لا"),
            CandidateOption(id="true", label="نعم"),
        ]
    elif len(candidates) < 2:
        raise ValueError(f"Row {row.get('id', index)} has fewer than 2 valid candidates")

    gold_id = str(row.get("gold", "")).strip()
    cand_id_set = {c.id for c in candidates}
    if gold_id not in cand_id_set:
        raise ValueError(
            f"Row {row.get('id', index)} gold={gold_id!r} not in candidate ids {sorted(cand_id_set)[:6]}"
        )

    raw_state = row.get("state", "")
    state_text = raw_state if isinstance(raw_state, str) else json.dumps(raw_state, ensure_ascii=False)
    criterion = str(row.get("question", "اختر الإجابة الصحيحة")).strip() or "اختر الإجابة الصحيحة"
    lang = str(row.get("language", "ar")).strip() or "ar"
    dialect = "mixed" if ("en" in lang.lower() or "mixed" in lang.lower()) else "msa"

    return DecisionCase(
        case_id=str(row.get("id", f"adb-{index}")),
        group_id=str(row.get("task", f"adb-grp-{index}")),
        split=SplitType.test,
        domain=str(row.get("task", "adb")),
        language=lang,
        dialect=dialect,
        source="arabic-decision-benchmark",
        license=str(row.get("license", "other")),
        task_type=task_type,
        state=StatePayload(
            state_version=compute_state_version(state_text, state_text),
            raw_text=state_text,
            normalized_text=state_text,
        ),
        criterion=criterion,
        candidates=candidates,
        gold_id=gold_id,
        is_ood=False,
        tags=[f"suite_b_{raw_type}"],
    )


def load_suite_b_slices(jsonl_path: str | Path) -> dict[str, Any]:
    """Load and parse the full benchmark into separate Native Arabic and Open-Jev slices."""
    native_cases: list[DecisionCase] = []
    openjev_cases: list[DecisionCase] = []
    native_by_type: Counter[str] = Counter()
    openjev_by_type: Counter[str] = Counter()
    errors: list[str] = []
    total_raw = 0

    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            total_raw += 1
            row = json.loads(line)
            try:
                dc = parse_suite_b_row(row, index=idx)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Row {idx} ({row.get('id')}): {exc}")
                continue

            if is_openjev_row(row):
                openjev_cases.append(dc)
                openjev_by_type[dc.task_type.value] += 1
            else:
                native_cases.append(dc)
                native_by_type[dc.task_type.value] += 1

    return {
        "total_raw": total_raw,
        "total_parsed": len(native_cases) + len(openjev_cases),
        "error_count": len(errors),
        "sample_errors": errors[:10],
        "native_arabic": {
            "cases": native_cases,
            "by_type": dict(sorted(native_by_type.items())),
        },
        "openjev_translated": {
            "cases": openjev_cases,
            "by_type": dict(sorted(openjev_by_type.items())),
        },
    }
