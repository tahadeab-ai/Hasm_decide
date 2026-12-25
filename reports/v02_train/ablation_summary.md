# Hasm_decide v0.2 — Training, K-Aware Calibration & Ablation Report
- **Winner:** `oddadmix_laya_arabic_zs_cal` | **GPU:** `Tesla T4` (14.56 GB) | **Runtime:** `502.37s` | **Errors:** `2`

| Variant | Acc | Macro-F1 | NLL | Brier | ECE | FAR | Cov | Sel.Acc | msa | yemeni | mixed | doc_triage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `oddadmix_laya_arabic_zs` | 0.8100 | 0.8732 | 0.8538 | 0.3042 | 0.0723 | 0.5167 | 0.8367 | 0.8526 | 0.8167 | 0.7524 | 0.8800 | 0.7333 |
| `oddadmix_laya_arabic_zs_cal` | 0.7933 | 0.8554 | 0.7253 | 0.3097 | 0.0779 | 0.2833 | 0.7133 | 0.9112 | 0.7750 | 0.7714 | 0.8533 | 0.4833 |
| `qarar_zs` | 0.2000 | 0.0232 | 1.5797 | 0.7646 | 0.1562 | 0.0000 | 0.0000 | None | 0.2000 | 0.2000 | 0.2000 | 0.0000 |
| `qarar_zs_cal` | 0.2033 | 0.0287 | 1.5774 | 0.7603 | 0.1721 | 0.0000 | 0.0033 | 1.0000 | 0.2083 | 0.2000 | 0.2000 | 0.0000 |
