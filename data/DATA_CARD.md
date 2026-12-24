# Hasm_decide Data Card

## Scope & License Policy

- **Project License:** Apache-2.0
- **Allowed Sources:** Original authored data and datasets with permissive commercial-compatible licenses (e.g., Apache-2.0, MIT, CC-BY-4.0 with attribution).
- **Disallowed Sources:** `CC-BY-NC` or any non-commercial / restricted dataset is strictly prohibited.

## Provenance

| File | Cases | Author | License | Purpose |
| --- | --- | --- | --- | --- |
| `data/sample_dryrun.jsonl` | 12 | `Hasm_decide` Phase 0 | `Apache-2.0` | End-to-end schema, CLI, metrics, and cross-platform dry-run verification |

## Split Isolation Policy

- Every case carries a `group_id` representing its logical source group or scenario cluster.
- Splits (`train`, `dev`, `calibration`, `test`) must be disjoint by `group_id` to prevent data leakage.
- Paired bootstrap confidence intervals in `eval/metrics.py` resample by `group_id` cluster.

## Text Preservation Policy

- `state.raw_text` preserves original Arabic text verbatim, including both Arabic-Indic numerals (e.g., `٢٠٢٦`) and Western numerals (e.g., `2026`).
- `state.normalized_text` holds a normalized representation used for downstream matching without mutating `raw_text`.
- `state.state_version` is a SHA-256 digest of the canonical state payload for optimistic verification at the safety gate.
