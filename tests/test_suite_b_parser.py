"""Unit tests for the full typed Suite B parser."""

from __future__ import annotations

import json
from pathlib import Path

from eval.suite_b_parser import is_openjev_row, load_suite_b_slices, parse_suite_b_row
from hasm_decide.contracts import TaskType


def test_parse_choice_noul_score_rows() -> None:
    choice_row = {
        "id": "c1",
        "task": "arbanking77__intent",
        "decision_type": "choice",
        "state": "بطاقتي موقوفة",
        "question": "ما النية؟",
        "language": "ar",
        "candidates": [
            {"label": "card_blocked", "definition": "البطاقة موقوفة"},
            {"label": "refund", "definition": "استرداد"},
        ],
        "gold": "card_blocked",
        "license": "other",
    }
    dc = parse_suite_b_row(choice_row)
    assert dc.task_type == TaskType.choice
    assert dc.gold_id == "card_blocked"
    assert not is_openjev_row(choice_row)

    noul_row = {
        "id": "n1",
        "task": "openjev__browser_drone",
        "decision_type": "noul",
        "state": "{\"width\": 12}",
        "question": "هل البكسل جزء من الجسم؟",
        "language": "ar",
        "candidates": [
            {"label": "false", "definition": "لا"},
            {"label": "true", "definition": "نعم"},
        ],
        "gold": "true",
        "license": "other",
    }
    dn = parse_suite_b_row(noul_row)
    assert dn.task_type == TaskType.noul
    assert dn.gold_id == "true"
    assert is_openjev_row(noul_row)

    score_row = {
        "id": "s1",
        "task": "arsarcasm_v2__sentiment",
        "decision_type": "score",
        "state": "الخدمة ممتازة",
        "question": "التقييم؟",
        "language": "ar",
        "candidates": [
            {"label": "0", "definition": "سلبي"},
            {"label": "1", "definition": "محايد"},
            {"label": "2", "definition": "إيجابي"},
        ],
        "gold": "2",
        "license": "other",
    }
    ds = parse_suite_b_row(score_row)
    assert ds.task_type == TaskType.score
    assert ds.gold_id == "2"


def test_load_suite_b_slices_separates_native_and_openjev(tmp_path: Path) -> None:
    p = tmp_path / "adb.jsonl"
    rows = [
        {
            "id": "n1", "task": "massive_ar__intent", "decision_type": "choice",
            "state": "شغل المنبه", "question": "النية؟", "language": "ar_msa",
            "candidates": [{"label": "alarm", "definition": "منبه"}, {"label": "music", "definition": "موسيقى"}],
            "gold": "alarm", "license": "other",
        },
        {
            "id": "o1", "task": "openjev__mailroom", "decision_type": "noul",
            "state": "بريد وارد", "question": "هل هو مهم؟", "language": "ar",
            "candidates": [{"label": "false", "definition": "لا"}, {"label": "true", "definition": "نعم"}],
            "gold": "false", "license": "other",
        },
    ]
    p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    res = load_suite_b_slices(p)
    assert res["total_raw"] == 2
    assert res["total_parsed"] == 2
    assert res["error_count"] == 0
    assert res["native_arabic"]["by_type"] == {"choice": 1}
    assert res["openjev_translated"]["by_type"] == {"noul": 1}
