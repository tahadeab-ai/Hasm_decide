# Hasm_decide

![Status: Active Development (Pre-release)](https://img.shields.io/badge/Status-Active%20Development%20(Pre--release)-orange)

> **Status:** Active Development (Pre-release)

**Hasm_decide** is a modular, Arabic-first, multimodal, calibrated decision system licensed under **Apache-2.0**.

It enforces a strict architectural separation between:
1. **Semantic judgment** (probabilistic, temperature-scaled decision packs with abstention support), and
2. **Execution permission** (a deterministic 4-tier risk matrix safety gate where model confidence can never bypass risk tiers).

## Modular Downloadable Packs

| Pack | Hugging Face Repo | Formats | Status |
| --- | --- | --- | --- |
| `core` | `tahadhiab/hasm-decide-core` | `pytorch`, `onnx-fp32`, `onnx-int8` | `phase-0-skeleton` |
| `doc` | `tahadhiab/hasm-decide-doc` | `onnx-fp32`, `onnx-int8`, `ncnn` | `planned-v0.4` |
| `vision` | `tahadhiab/hasm-decide-vision` | `ncnn-fp16`, `onnx-fp32` | `planned-v0.4` |
| `cloud` | `null` (verify per backend) | `clef-2-flash-9b`, `nemotron-3.5-decision-8b` | `planned-v0.4` |

See [`registry/model_registry.json`](registry/model_registry.json) for full pack metadata.

## Phase 0 Status

This repository is currently at **Phase 0 (`v0.0.1`)**:
- Strict Pydantic v2 data contracts (`src/hasm_decide/contracts.py`) and exported JSON Schemas (`schemas/`).
- Temperature scaling and abstention policy (`src/hasm_decide/policy/calibration.py`).
- Deterministic 4-tier risk safety gate (`src/hasm_decide/policy/safety_gate.py`).
- Reproducible run manifests with SHA-256 dataset hashing and git metadata (`src/hasm_decide/manifest.py`).
- Pure-NumPy evaluation metrics and JSONL evaluation runner (`eval/`).
- Deterministic Arabic rule-based baseline pack (`src/hasm_decide/packs/rule_baseline.py`) for dry-run verification.
- 12 Apache-2.0 Arabic dry-run cases (`data/sample_dryrun.jsonl`) and a CPU-only Kaggle verification notebook (`notebooks/00_kaggle_dryrun.ipynb`).

No pretrained model weights or production evaluation splits are published in Phase 0.

## Quick Start

```bash
pip install -e ".[dev]"
hasm-decide export-schemas
hasm-decide registry
hasm-decide validate data/sample_dryrun.jsonl
pytest -v
hasm-decide dryrun --input data/sample_dryrun.jsonl --output-dir artifacts/dryrun
```

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
