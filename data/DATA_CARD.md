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
| `data/splits_v02/train.jsonl` | 600 | `Hasm_decide` v0.2 | `Apache-2.0` | `train` | `88b4e73e9368713ca3543bf9fb67b6647c09fe41254bc5f1488c92f9d6efd8ad` | Head-only & LoRA fine-tuning split |
| `data/splits_v02/dev.jsonl` | 150 | `Hasm_decide` v0.2 | `Apache-2.0` | `dev` | `90095b59da34205c828aec094fea22dbd6adf41380596de169fb9435da3650c7` | Checkpoint & hyperparameter selection split |
| `data/splits_v02/calibration.jsonl` | 150 | `Hasm_decide` v0.2 | `Apache-2.0` | `calibration` | `dadec3c4cd12417063a185cbbfa02c89ee8dacf95008eb879693d9630b50205d` | K-aware temperature & abstention threshold fitting split |

## Leak-Free Split Audit (`eval/validate_splits.py`)
- **Zero `group_id` overlap** across `train`, `dev`, `calibration`, and frozen `hasm_eval_ar_v01.jsonl`.
- **Zero exact or normalized `raw_text` overlap** across any two splits.
- **Max cross-split token Jaccard vs frozen `hasm_eval_ar_v01.jsonl`:** `0.5000` (strict threshold `< 0.75`, `0` violations).
- **Split distributions:**
  - `train` (600): domains `mcp_routing=180, silent_exec=150, doc_triage=120, ood_abstention=150`; dialects `msa=217, yemeni=238, mixed=145`; `opt_6_plus=213`
  - `dev` (150): domains `mcp_routing=45, silent_exec=38, doc_triage=30, ood_abstention=37`; dialects `msa=61, yemeni=59, mixed=30`; `opt_6_plus=54`
  - `calibration` (150): domains `mcp_routing=45, silent_exec=37, doc_triage=30, ood_abstention=38`; dialects `msa=61, yemeni=59, mixed=30`; `opt_6_plus=54`

## Known Limitations & Audit Status
- `hasm_eval_ar_v01.jsonl` (300 cases) and `splits_v02` (900 cases) are initial measurement & training benchmarks; they are not exhaustive of all Yemeni sub-dialects or production workflows.
- **Human second-reviewer audit status:** `pending_second_reviewer` for Yemeni dialect nuances and disputed/ambiguous edge cases.

## Split Isolation & Text Preservation Policy
- `data/hasm_eval_ar_v01.jsonl` and `nomeda-lab/arabic-decision-benchmark` are strictly **frozen `test`-only** and must never be used for training, model selection, or calibration fitting.
- `state.raw_text` preserves original Arabic text verbatim, including Arabic-Indic numerals (`٢٠٢٦`) and Western numerals (`2026`).
