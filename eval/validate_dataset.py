"""Strict validator for the 300-case Arabic/Yemeni evaluation benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from hasm_decide.contracts import DecisionCase

EXPECTED_TOTAL = 300
EXPECTED_DOMAINS = {
    "mcp_routing": 100,
    "silent_exec": 80,
    "doc_triage": 60,
    "ood_abstention": 60,
}
EXPECTED_DIALECTS = {
    "msa": 120,
    "yemeni": 105,
    "mixed": 75,
}
MIN_TAG_COUNTS = {
    "minimal_pair": 50,
    "negation": 45,
    "arabic_digits": 35,
    "unseen_option": 30,
    "permuted_options": 30,
    "opt_2": 40,
    "opt_5": 100,
    "opt_10": 60,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_benchmark(path: str | Path) -> dict[str, object]:
    target = Path(path)
    cases: list[DecisionCase] = []
    errors: list[str] = []

    with open(target, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                cases.append(DecisionCase.model_validate(json.loads(line)))
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Line {line_no}: schema error: {exc}")

    if errors:
        raise ValueError("\n".join(errors))

    total = len(cases)
    if total != EXPECTED_TOTAL:
        errors.append(f"Expected exactly {EXPECTED_TOTAL} cases, got {total}")

    # Unique case_id and unique raw_text + candidate order
    case_ids = [c.case_id for c in cases]
    if len(case_ids) != len(set(case_ids)):
        errors.append("Duplicate case_id values detected")

    raw_texts = [c.state.raw_text.strip() for c in cases]
    dup_raw = [txt for txt, cnt in Counter(raw_texts).items() if cnt > 1]
    if dup_raw:
        errors.append(f"Found {len(dup_raw)} duplicate raw_text entries (first: {dup_raw[0]!r})")

    # License purity & split isolation
    bad_licenses = {c.case_id: c.license for c in cases if c.license != "Apache-2.0"}
    if bad_licenses:
        errors.append(f"Non-Apache-2.0 licenses found: {list(bad_licenses.items())[:5]}")

    bad_splits = {c.case_id: c.split.value for c in cases if c.split.value != "test"}
    if bad_splits:
        errors.append(f"Non-test split entries found: {list(bad_splits.items())[:5]}")

    # Domain & dialect counts
    domain_counts = Counter(c.domain for c in cases)
    for dom, expected in EXPECTED_DOMAINS.items():
        if domain_counts.get(dom, 0) != expected:
            errors.append(f"Domain {dom!r}: expected {expected}, got {domain_counts.get(dom, 0)}")

    dialect_counts = Counter(c.dialect for c in cases)
    for dia, expected in EXPECTED_DIALECTS.items():
        if dialect_counts.get(dia, 0) != expected:
            errors.append(f"Dialect {dia!r}: expected {expected}, got {dialect_counts.get(dia, 0)}")

    # Tag counts & option count consistency
    tag_counts: Counter[str] = Counter()
    opt_len_counts: Counter[int] = Counter()
    gold_pos_bucket: Counter[str] = Counter()
    minimal_groups: set[str] = set()

    for c in cases:
        opt_len_counts[len(c.candidates)] += 1
        for tag in c.tags:
            tag_counts[tag] += 1
        if "minimal_pair" in c.tags:
            minimal_groups.add(c.group_id)

        ids = [opt.id for opt in c.candidates]
        if c.gold_id in ids:
            idx = ids.index(c.gold_id)
            if idx == 0:
                gold_pos_bucket["first"] += 1
            elif idx == len(ids) - 1:
                gold_pos_bucket["last"] += 1
            else:
                gold_pos_bucket["middle"] += 1
        else:
            gold_pos_bucket["external_abstain"] += 1

    for tag, minimum in MIN_TAG_COUNTS.items():
        if tag_counts.get(tag, 0) < minimum:
            errors.append(f"Tag {tag!r}: expected >= {minimum}, got {tag_counts.get(tag, 0)}")

    if len(minimal_groups) < 25:
        errors.append(f"Expected >= 25 minimal_pair groups, got {len(minimal_groups)}")

    if opt_len_counts.get(2, 0) < 40:
        errors.append(f"Expected >= 40 2-option cases, got {opt_len_counts.get(2, 0)}")
    if opt_len_counts.get(5, 0) < 100:
        errors.append(f"Expected >= 100 5-option cases, got {opt_len_counts.get(5, 0)}")
    if opt_len_counts.get(10, 0) < 60:
        errors.append(f"Expected >= 60 10-option cases, got {opt_len_counts.get(10, 0)}")

    # Near-duplicate Jaccard check outside minimal_pair groups
    def _tokens(text: str) -> set[str]:
        return set(text.lower().split())

    near_dups = 0
    non_mp = [c for c in cases if "minimal_pair" not in c.tags]
    toks = [_tokens(c.state.normalized_text) for c in non_mp]
    for i in range(len(non_mp)):
        ti = toks[i]
        if not ti:
            continue
        for j in range(i + 1, len(non_mp)):
            tj = toks[j]
            if not tj:
                continue
            inter = len(ti & tj)
            union = len(ti | tj)
            if union > 0 and (inter / union) >= 0.85:
                near_dups += 1
    if near_dups > 0:
        errors.append(f"Found {near_dups} near-duplicate pairs (Jaccard >= 0.85) outside minimal_pair groups")

    summary = {
        "file": target.as_posix(),
        "dataset_sha256": sha256_file(target),
        "total": total,
        "unique_raw_texts": len(set(raw_texts)),
        "near_duplicates_outside_mp": near_dups,
        "domains": dict(sorted(domain_counts.items())),
        "dialects": dict(sorted(dialect_counts.items())),
        "tags": dict(sorted(tag_counts.items())),
        "minimal_pair_groups": len(minimal_groups),
        "option_counts": {str(k): v for k, v in sorted(opt_len_counts.items())},
        "gold_positions": dict(sorted(gold_pos_bucket.items())),
        "errors": errors,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Hasm_decide v0.1 300-case benchmark.")
    parser.add_argument("input", help="Path to JSONL benchmark file.")
    args = parser.parse_args(argv)
    summary = validate_benchmark(args.input)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["errors"]:
        print(f"VALIDATION FAILED with {len(summary['errors'])} error(s).", file=sys.stderr)
        return 1
    print("VALIDATION PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
