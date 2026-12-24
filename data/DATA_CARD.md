# Hasm_decide Data Card

## Scope & License Policy

- **Project License:** Apache-2.0
- **Allowed Sources:** Original authored data and datasets with permissive commercial-compatible licenses (e.g., Apache-2.0, MIT, CC-BY-4.0 with attribution).
- **Disallowed Sources:** `CC-BY-NC` or any non-commercial / restricted dataset is strictly prohibited.
- **External Read-Only Benchmarks:** `nomeda-lab/arabic-decision-benchmark` (`license: other`, pinned at `7a574838ee8705d7d8fe9309ed480a0ba41196dd`) is strictly used as a frozen read-only evaluation test set and is **never** mixed into Apache-2.0 training or authored datasets.

## Provenance

| File | Cases | Author | License | Split | SHA-256 | Purpose |
| --- | ---: | --- | --- | --- | --- | --- |
| `data/sample_dryrun.jsonl` | 12 | `Hasm_decide` Phase 0 | `Apache-2.0` | `test` | — | End-to-end schema, CLI, metrics, and cross-platform dry-run |
| `data/hasm_eval_ar_v01.jsonl` | 300 | `Hasm_decide` v0.1 | `Apache-2.0` | `test` | `ce006dcbe90823528961ace11f7e68797ff913d65e16a35428da806a1fdf87f1` | Frozen independent Arabic/Yemeni/mixed evaluation benchmark |

## `hasm_eval_ar_v01.jsonl` Slice Distribution

### Domains (Total = 300)
- `mcp_routing`: 100
- `silent_exec`: 80
- `doc_triage`: 60
- `ood_abstention`: 60 (`is_ood=true`, `gold_id` in `{"REVIEW", "NO_MATCH"}`)

### Dialects (Total = 300)
- `msa` (Modern Standard Arabic): 120 (40%)
- `yemeni` (Natural Yemeni Arabic, authored directly — never machine-translated): 105 (35%)
- `mixed` (Arabic + English code-switching): 75 (25%)

### Stress Tags
- `minimal_pair`: 52 cases (26 groups sharing `group_id`)
- `negation`: 62 cases
- `arabic_digits`: 38 cases (Arabic-Indic digits preserved verbatim in `raw_text`)
- `unseen_option`: 41 cases
- `permuted_options`: 81 cases
- `opt_2`: 41 cases
- `opt_5`: 146 cases
- `opt_10`: 67 cases
- Remaining: 20 cases with 3 options, 26 cases with 4 options

### Validation Summary
- `unique_raw_texts`: 300 / 300
- `near_duplicates_outside_mp`: 0 (Jaccard >= 0.85)
- `gold_positions`: `first=68`, `middle=152`, `last=80`

## Known Limitations & Audit Status

- 300 cases is an initial v0.1 measurement benchmark; it is **not** exhaustive of all Yemeni sub-dialects (e.g., Sana'ani, Ta'izzi, Adeni, Hadrami, Tihami) or production workflows.
- **Human second-reviewer audit status:** `pending_second_reviewer` for Yemeni dialect nuances and disputed/ambiguous edge cases.

## Split Isolation & Text Preservation Policy

- Every case carries a `group_id` representing its logical source group or minimal-pair cluster.
- `data/hasm_eval_ar_v01.jsonl` is strictly **`test`-only** and must never be used for training, fine-tuning, or prompt-tuning.
- `state.raw_text` preserves original Arabic text verbatim, including both Arabic-Indic numerals (`٢٠٢٦`) and Western numerals (`2026`).
- `state.normalized_text` holds a normalized representation without mutating `raw_text`.
- `state.state_version` is a SHA-256 digest of the canonical state payload for optimistic verification at the safety gate.
