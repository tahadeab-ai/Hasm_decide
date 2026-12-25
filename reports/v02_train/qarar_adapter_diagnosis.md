# QARAR Adapter Diagnosis (`nomeda-lab/qarar@5b0e02eb`)

## Phase 1 Symptom
In Phase 1 (`artifacts/kaggle_01_baseline/v01_out/hasm_eval_ar/qarar/predictions.jsonl`), `nomeda-lab/qarar` returned near-uniform probability distributions across 5-option `choice` cases (`0.2123`–`0.2180`). With flat `abstain_threshold = 0.60`, this caused 100% abstention (`coverage = 0.0`, `selective_accuracy = None`, `selective_risk = None`).

## Phase 2 Fixes & Live GPU Diagnostic
1. Added `QararDecisionAdapter` (`src/hasm_decide/packs/hf_decision_adapter.py`) supporting `choice`, `noul` (scalar unpacking), and `score` (ordered list criteria).
2. Added full typed Suite B parser (`eval/suite_b_parser.py`), restoring **100% coverage (`5,635 / 5,635`)** across `choice` (`2,328`), `noul` (`2,310`), and `score` (`997`).
3. Live Kaggle T4 GPU raw response from `qarar.load("nomeda-lab/qarar").predict(...)` (`qarar==1.0.2`):
   ```json
   {
     "answers": {
       "decision": {
         "type": "choice",
         "choice": "inspect_logs",
         "probabilities": {
           "search_docs": 0.2052,
           "summarize_text": 0.1853,
           "inspect_logs": 0.2269,
           "fetch_issue": 0.1943,
           "preview_file": 0.1884
         },
         "answer_confidence": 0.2269,
         "abstain": true
       }
     },
     "usage": {"questions": 1, "state_tokens": 14, "state_chunks": 1, "encoder_calls": 2, "cache_hits": 0, "truncated": false}
   }
   ```
4. **Verified Post-Fix Full Suite B Results (`5,635 / 5,635`):**
   - **Native Arabic (`3,474`):** `0.3305` overall (`choice=0.2566`, `noul=0.5119`, `score=0.2821`)
   - **Translated Open-Jev (`2,161`):** `0.4021` overall (`choice=0.2125`, `noul=0.5108`, `score=0.1970`)
   - **Conclusion:** Our adapter and parser are verified clean; the near-uniform probabilities occur inside `nomeda-lab/qarar` / `qarar==1.0.2` itself (near chance on `noul` at `0.51`). Needs upstream weight/revision inspection before using QARAR as a mobile track.
