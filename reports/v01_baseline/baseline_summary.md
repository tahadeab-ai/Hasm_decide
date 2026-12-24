# Hasm_decide v0.1 — Kaggle GPU Baseline Evaluation Summary

- **Git SHA:** `ed25afd0f52f3c1c082e7c8f1264815405e1105d`
- **GPU:** `Tesla T4` (14.56 GB)
- **Runtime:** `411.42s`
- **Errors:** `0`

## Suite A — `hasm_eval_ar_v01.jsonl` (n=300)

| Model | Acc | Macro-F1 | NLL | Brier | ECE | FAR | OOS | VRAM (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hasm_rule_baseline` | 0.5300 | 0.5912 | 0.7573 | 0.3478 | 0.2029 | 0.0000 | 0.0000 | 0.0 |
| `qarar` | 0.2000 | 0.0232 | 1.5772 | 0.7620 | 0.1577 | 0.0000 | 0.0000 | 588.9 |
| `laya_multilingual` | 0.7433 | 0.7735 | 0.9093 | 0.3437 | 0.1347 | 0.2833 | 0.0000 | 2077.6 |
| `oddadmix_laya_arabic` | 0.8100 | 0.8732 | 0.8538 | 0.3042 | 0.0723 | 0.5167 | 0.0000 | 3334.1 |
