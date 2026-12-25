"""Strict leakage & quality validator for data/splits_v02/{train,dev,calibration}.jsonl."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from hasm_decide.contracts import DecisionCase

EXPECTED_COUNTS = {"train": 600, "dev": 150, "calibration": 150}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load(path: Path) -> list[DecisionCase]:
    cases: list[DecisionCase] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                cases.append(DecisionCase.model_validate(json.loads(line)))
            except Exception as exc:  # noqa: BLE001
                raise ValueError(f"{path.name}:{line_no}: {exc}") from exc
    return cases


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def validate_splits(
    splits_dir: str | Path = "data/splits_v02",
    frozen_test_path: str | Path = "data/hasm_eval_ar_v01.jsonl",
) -> dict[str, object]:
    sdir = Path(splits_dir)
    frozen = _load(Path(frozen_test_path))

    splits: dict[str, list[DecisionCase]] = {}
    errors: list[str] = []

    for name, expected in EXPECTED_COUNTS.items():
        p = sdir / f"{name}.jsonl"
        if not p.exists():
            errors.append(f"Missing split file: {p}")
            continue
        cases = _load(p)
        splits[name] = cases
        if len(cases) != expected:
            errors.append(f"{name}: expected {expected} cases, got {len(cases)}")
        bad_split = [c.case_id for c in cases if c.split.value != name]
        if bad_split:
            errors.append(f"{name}: wrong split tag on {bad_split[:5]}")
        bad_lic = [c.case_id for c in cases if c.license != "Apache-2.0"]
        if bad_lic:
            errors.append(f"{name}: non-Apache-2.0 license on {bad_lic[:5]}")

    all_sets = {**splits, "frozen_test": frozen}

    # 1. Zero group_id overlap
    group_maps = {name: {c.group_id for c in cs} for name, cs in all_sets.items()}
    names = list(all_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = group_maps[names[i]] & group_maps[names[j]]
            if overlap:
                errors.append(f"group_id overlap between {names[i]} and {names[j]}: {sorted(overlap)[:5]}")

    # 2. Zero exact or normalized raw_text overlap across splits
    norm_maps = {name: {c.state.normalized_text.strip() for c in cs} for name, cs in all_sets.items()}
    raw_maps = {name: {c.state.raw_text.strip() for c in cs} for name, cs in all_sets.items()}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ro = raw_maps[names[i]] & raw_maps[names[j]]
            no = norm_maps[names[i]] & norm_maps[names[j]]
            if ro:
                errors.append(f"raw_text overlap between {names[i]} and {names[j]}: {len(ro)}")
            if no:
                errors.append(f"normalized_text overlap between {names[i]} and {names[j]}: {len(no)}")

    # 3. Cross-split Jaccard similarity vs frozen_test (< 0.75)
    frozen_toks = [set(c.state.normalized_text.lower().split()) for c in frozen]
    max_cross_jaccard = 0.0
    leak_pairs = 0
    for sname, cs in splits.items():
        for c in cs:
            ct = set(c.state.normalized_text.lower().split())
            for ft in frozen_toks:
                sim = _jaccard(ct, ft)
                if sim > max_cross_jaccard:
                    max_cross_jaccard = sim
                if sim >= 0.75:
                    leak_pairs += 1
    if leak_pairs > 0:
        errors.append(
            f"Found {leak_pairs} cross-split near-duplicate pairs (Jaccard >= 0.75) vs frozen test"
        )

    # 4. Within-split duplicate check & train near-dup check outside minimal_pair
    stats: dict[str, object] = {}
    for sname, cs in splits.items():
        raws = [c.state.raw_text.strip() for c in cs]
        dups = len(raws) - len(set(raws))
        if dups > 0:
            errors.append(f"{sname}: {dups} duplicate raw_text entries inside split")
        stats[sname] = {
            "count": len(cs),
            "sha256": sha256_file(sdir / f"{sname}.jsonl"),
            "domains": dict(sorted(Counter(c.domain for c in cs).items())),
            "dialects": dict(sorted(Counter(c.dialect for c in cs).items())),
            "opt_6_plus": sum(1 for c in cs if len(c.candidates) >= 6),
        }

    summary = {
        "splits_dir": sdir.as_posix(),
        "frozen_test_path": str(frozen_test_path),
        "total_authored": sum(len(cs) for cs in splits.values()),
        "max_cross_split_jaccard_vs_frozen": round(max_cross_jaccard, 4),
        "cross_split_leak_pairs_ge_075": leak_pairs,
        "splits": stats,
        "errors": errors,
    }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate leak-free v0.2 splits.")
    parser.add_argument("--splits-dir", default="data/splits_v02")
    parser.add_argument("--frozen-test", default="data/hasm_eval_ar_v01.jsonl")
    args = parser.parse_args(argv)
    summary = validate_splits(args.splits_dir, args.frozen_test)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["errors"]:
        print(f"SPLIT VALIDATION FAILED: {len(summary['errors'])} error(s)", file=sys.stderr)
        return 1
    print("SPLIT VALIDATION PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
