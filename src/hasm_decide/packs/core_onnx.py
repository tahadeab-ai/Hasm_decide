"""Offline CPU ONNX Runtime decision pack for Hasm_decide (core & mobile)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from hasm_decide.contracts import DecisionCase, DecisionResponse, TimingMs
from hasm_decide.policy.calibration import (
    CalibrationConfig,
    apply_k_aware_abstention,
    apply_temperature_scaling,
)
from hasm_decide.policy.safety_gate import evaluate_permission

MAX_CANDIDATES = 32
MAX_TEXT_CHARS = 8192

ORT_TYPE_TO_NP_DTYPE: dict[str, Any] = {
    "tensor(bool)": np.bool_,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
    "tensor(int16)": np.int16,
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
}


def cast_feed_for_session(session: Any, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Cast input arrays to the exact NumPy dtype expected by an ORT InferenceSession."""
    out: dict[str, np.ndarray] = {}
    for inp in session.get_inputs():
        if inp.name not in feed:
            continue
        arr = np.asarray(feed[inp.name])
        expected = ORT_TYPE_TO_NP_DTYPE.get(inp.type)
        if expected is not None and arr.dtype != expected:
            arr = arr.astype(expected)
        out[inp.name] = arr
    return out


class OnnxDecisionPack:
    """Standalone ONNX Runtime CPU decision pack loaded purely from a local directory.

    Required files inside ``pack_dir``:
      - ``model_int8.onnx`` (or explicit ``onnx_filename``)
      - ``pack_config.json``
      - ``calibration.json``
      - tokenizer directory or ``tokenizer.json`` (loaded offline)
    """

    def __init__(
        self,
        pack_dir: str | Path,
        *,
        onnx_filename: str = "model_int8.onnx",
        providers: list[str] | None = None,
    ) -> None:
        import onnxruntime as ort

        self.pack_dir = Path(pack_dir)
        cfg_path = self.pack_dir / "pack_config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing pack_config.json in {self.pack_dir}")
        self.pack_config: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))

        cal_path = self.pack_dir / "calibration.json"
        if cal_path.exists():
            self.calibration = CalibrationConfig.load(cal_path)
        else:
            self.calibration = CalibrationConfig()

        onnx_path = self.pack_dir / onnx_filename
        if not onnx_path.exists():
            raise FileNotFoundError(f"Missing ONNX model {onnx_path}")
        self.onnx_path = onnx_path

        self.pack_name = str(self.pack_config.get("pack_name", self.pack_dir.name))
        self.backbone_type = str(self.pack_config.get("backbone_type", "silma"))
        self.max_length = int(self.pack_config.get("max_length", 256))
        self.cand_max_length = int(self.pack_config.get("cand_max_length", 96))
        self.head_max_len = int(self.pack_config.get("head_max_len", 256))

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_opts,
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]
        self.tokenizer = self._load_tokenizer()

    def _load_tokenizer(self) -> Any:
        if self.backbone_type == "synthetic":
            return None
        from transformers import AutoTokenizer

        tok_dir = self.pack_dir / "tokenizer"
        target = tok_dir if tok_dir.exists() else self.pack_dir
        return AutoTokenizer.from_pretrained(str(target), local_files_only=True)

    def _prepare_silma_inputs(self, case: DecisionCase) -> dict[str, np.ndarray]:
        if self.backbone_type == "synthetic":
            k = len(case.candidates)
            return {
                "state_input_ids": np.ones((1, 4), dtype=np.int64),
                "state_attention_mask": np.ones((1, 4), dtype=np.int64),
                "cand_input_ids": np.ones((k, 4), dtype=np.int64),
                "cand_attention_mask": np.ones((k, 4), dtype=np.int64),
            }
        cand_texts = [f"{opt.id}: {opt.label}" for opt in case.candidates]
        s_enc = self.tokenizer(
            case.state.raw_text,
            return_tensors="np",
            truncation=True,
            max_length=self.max_length,
            padding=True,
        )
        c_enc = self.tokenizer(
            cand_texts,
            return_tensors="np",
            truncation=True,
            max_length=self.cand_max_length,
            padding=True,
        )
        return {
            "state_input_ids": s_enc["input_ids"].astype(np.int64),
            "state_attention_mask": s_enc["attention_mask"].astype(np.int64),
            "cand_input_ids": c_enc["input_ids"].astype(np.int64),
            "cand_attention_mask": c_enc["attention_mask"].astype(np.int64),
        }

    def _prepare_laya_inputs(self, case: DecisionCase) -> dict[str, np.ndarray]:
        mask_id = int(self.tokenizer.mask_token_id)
        cls_id = int(self.tokenizer.cls_token_id)
        sep_id = int(self.tokenizer.sep_token_id)
        mask_tok = self.tokenizer.mask_token or "[MASK]"
        qtype_map = {"choice": 0, "score": 1, "noul": 2}
        qtype_id = qtype_map.get(case.task_type.value, 0)

        head_ids = self.tokenizer(
            f"{case.task_type.value}: {case.criterion}".replace(mask_tok, " "),
            add_special_tokens=False,
        )["input_ids"]
        opt_ids = [
            [mask_id]
            + self.tokenizer(f" {o.id}: {o.label}".replace(mask_tok, " "), add_special_tokens=False)[
                "input_ids"
            ][:48]
            for o in case.candidates
        ]
        opt_budget = self.head_max_len - sum(len(o) for o in opt_ids)
        if opt_budget < 16:
            per = max(4, (self.head_max_len - 16) // max(1, len(opt_ids)))
            opt_ids = [o[:per] for o in opt_ids]
            opt_budget = self.head_max_len - sum(len(o) for o in opt_ids)
        head_ids = head_ids[: max(8, opt_budget)]
        ids = [cls_id] + head_ids + [sep_id]
        markers: list[int] = []
        for o in opt_ids:
            markers.append(len(ids))
            ids.extend(o)
        ids.append(sep_id)
        room = max(0, self.max_length - len(ids) - 1)
        st = self.tokenizer(case.state.raw_text.replace(mask_tok, " "), add_special_tokens=False)[
            "input_ids"
        ][:room]
        ids = (ids + st + [sep_id])[: self.max_length]
        valid_markers = [m for m in markers if m < self.max_length]
        k = len(valid_markers)
        return {
            "input_ids": np.array([ids], dtype=np.int64),
            "attention_mask": np.ones((1, len(ids)), dtype=np.int64),
            "marker_pos": np.array([valid_markers], dtype=np.int64),
            "marker_mask": np.ones((1, k), dtype=np.int64),
            "qtype": np.array([qtype_id], dtype=np.int64),
        }

    def decide(
        self,
        case: DecisionCase,
        *,
        state_version_verified: bool = True,
    ) -> DecisionResponse:
        """Run calibrated ONNX Runtime CPU inference on a single DecisionCase."""
        t_pre_start = time.perf_counter()

        # Guard against empty or oversized inputs by returning safe abstention
        if (
            not case.state.raw_text.strip()
            or len(case.state.raw_text) > MAX_TEXT_CHARS
            or len(case.candidates) < 2
            or len(case.candidates) > MAX_CANDIDATES
        ):
            uniform = 1.0 / max(1, len(case.candidates))
            probs = {opt.id: uniform for opt in case.candidates}
            t_pre_end = time.perf_counter()
            return DecisionResponse(
                case_id=case.case_id,
                state_version=case.state.state_version,
                selected_id="REVIEW",
                abstained=True,
                abstain_reason="input_out_of_limits",
                probabilities=probs,
                permission_verdict=evaluate_permission("REVIEW", True, case.candidates, state_version_verified),
                pack_used=self.pack_name,
                timing_ms=TimingMs(preprocess=round((t_pre_end - t_pre_start) * 1000.0, 4), inference=0.0),
            )

        if self.backbone_type == "laya":
            feed = self._prepare_laya_inputs(case)
        else:
            feed = self._prepare_silma_inputs(case)
        # Keep and cast only tensors expected by the ONNX graph
        feed = cast_feed_for_session(self.session, feed)
        t_pre_end = time.perf_counter()

        t_inf_start = time.perf_counter()
        raw_logits = self.session.run(self.output_names[:1], feed)[0]
        arr = np.asarray(raw_logits, dtype=np.float64).reshape(-1)
        cids = [opt.id for opt in case.candidates]
        logits_dict = {cid: float(arr[i]) for i, cid in enumerate(cids[: len(arr)])}
        temp = self.calibration.temperature_for_k(len(logits_dict))
        probs = apply_temperature_scaling(logits_dict, temperature=temp)
        selected_id, abstained, reason = apply_k_aware_abstention(probs, self.calibration)
        verdict = evaluate_permission(
            selected_id=selected_id,
            abstained=abstained,
            candidates=case.candidates,
            state_version_verified=state_version_verified,
        )
        t_inf_end = time.perf_counter()

        return DecisionResponse(
            case_id=case.case_id,
            state_version=case.state.state_version,
            selected_id=selected_id,
            abstained=abstained,
            abstain_reason=reason,
            probabilities=probs,
            permission_verdict=verdict,
            pack_used=self.pack_name,
            timing_ms=TimingMs(
                preprocess=round((t_pre_end - t_pre_start) * 1000.0, 4),
                inference=round((t_inf_end - t_inf_start) * 1000.0, 4),
            ),
        )
