# QARAR Adapter Diagnosis (`nomeda-lab/qarar@5b0e02eb`)

## Phase 1 Symptom
In Phase 1 (`artifacts/kaggle_01_baseline/v01_out/hasm_eval_ar/qarar/predictions.jsonl`), `nomeda-lab/qarar` returned near-uniform probability distributions across 5-option `choice` cases (e.g., `mcp-001`..`mcp-005` top probabilities between `0.2123` and `0.2180`, with `inspect_logs` ranked highest on almost every prompt regardless of text). With the flat Phase 1 `abstain_threshold = 0.60`, this caused 100% abstention (`coverage = 0.0`, `selective_accuracy = None`, `selective_risk = None`).

On Suite B (`arabic-decision-benchmark`), Phase 1's generic parser also only parsed `926 / 3,474` native Arabic rows (all `noul` rows!) and `1,385 / 2,161` Open-Jev rows (almost all `noul` rows!), and `extract_answer_probs` did **not** handle `noul` scalar outputs (`{"noul": p_true}`) or `score` ordered-list criteria — causing `0.0000` accuracy on Suite B.

## Verified Findings from Metadata (`config.json`, `temperatures.json`, `thresholds.json`, `README.md`)
- `qarar` package on PyPI: `1.0.2` (`requires_dist`: `torch>=2.2`, `transformers>=4.44`, `safetensors>=0.4`, `huggingface_hub>=0.23`, `numpy>=1.24`, `PyYAML`).
- Architecture: `silma-ai/silma-embedding-matryoshka-v0.1` (`768-d`, 12 layers, `encoder_max_len=512`) + 4 decision blocks (`d_model=384`, `option_state_xattn=true`).
- Pre-fitted `temperatures.json` uses per-`(type × option-count)` scaling:
  - `choice`: `2 -> 1.4201`, `3-5 -> 1.1642`, `6-10 -> 0.9864`, `11+ -> 0.9307`, `default -> 1.0584`
  - `noul`: `2 -> 1.6277`
  - `score`: `3-5 -> 1.2412`
- Pre-fitted `thresholds.json`: `noul -> 0.8468`, `choice -> 0.7524`, `score -> 0.8862`.

## Root Causes & Fixes Applied in `v0.2`
1. **Typed question & answer extraction (`src/hasm_decide/packs/hf_decision_adapter.py`):**
   - Added `QararDecisionAdapter` which explicitly formats:
     - `choice`: `criteria = {opt.id: opt.label}`
     - `noul`: `criteria = {"false": ..., "true": ...}` and unpacks scalar `ans["noul"]` into `{"false": 1 - p, "true": p}` when `probabilities` dict is absent.
     - `score`: `criteria` as ordered `list[str]` of labels (matching QARAR/Laya README contract) and maps list/indexed probability outputs back to candidate IDs.
   - Normalized `option_id -> label` passing and preserved raw Arabic text untouched.
2. **Suite B full typed parser (`eval/suite_b_parser.py`):**
   - Fixed field mapping to the actual `nomeda-lab/arabic-decision-benchmark` JSONL schema (`decision_type`, `question`, `candidates: [{"label", "definition"}]`, `gold`), restoring **100% coverage (`5,635 / 5,635`)** across `choice` (2,328), `noul` (2,310), and `score` (997).
3. **Live GPU diagnostic added in Phase 2 notebook Stage A:**
   - Stage A logs the exact raw output dict of `qarar.predict(...)`, checks for `bf16`/weight-loading warnings, and compares `qarar`'s `state` + `criteria` formatting on both `hasm_eval_ar_v01` and `arabic-decision-benchmark` Native Arabic slice.
