"""Track 1 training script: oddadmix/laya-arabic (~322M Core Track).

Strictly loads oddadmix/laya-arabic's OWN tokenizer, asserts every token ID is
in-bounds on CPU before CUDA, trains Head-Only or LoRA with OOD-aware loss,
selects best epoch strictly on dev.jsonl, fits K-aware calibration strictly on
calibration.jsonl, and exports a merged PyTorch checkpoint for Phase 3 ONNX.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from eval.metrics import accuracy, compute_slice_metrics, paired_bootstrap_diff_ci
from eval.run_eval import load_cases
from eval.suite_b_parser import load_suite_b_slices
from hasm_decide.contracts import DecisionCase, TaskType
from hasm_decide.manifest import build_manifest
from hasm_decide.policy.calibration import (
    CalibrationConfig,
    apply_k_aware_abstention,
    apply_temperature_scaling,
    fit_calibration_params,
)
from hasm_decide.training import assert_token_ids_in_vocab


def probs_to_logits(probs: dict[str, float]) -> dict[str, float]:
    return {k: math.log(max(1e-9, min(1.0, float(v)))) for k, v in probs.items()}


def score_dataset(
    cases: list[DecisionCase],
    probs_list: list[dict[str, float]],
    cal_cfg: CalibrationConfig | None = None,
    flat_th: float = 0.60,
) -> tuple[dict[str, Any], list[str], list[dict[str, Any]]]:
    records, preds, failures = [], [], []
    for c, raw_p in zip(cases, probs_list):
        cids = [o.id for o in c.candidates]
        if cal_cfg is not None:
            p_use = apply_temperature_scaling(
                probs_to_logits(raw_p), temperature=cal_cfg.temperature_for_k(len(cids))
            )
            sel, abst, _ = apply_k_aware_abstention(p_use, cal_cfg)
        else:
            tot = sum(max(0.0, raw_p.get(cid, 0.0)) for cid in cids) or 1.0
            p_use = {cid: max(0.0, raw_p.get(cid, 0.0)) / tot for cid in cids}
            top_id, top_p = max(p_use.items(), key=lambda x: x[1])
            fb = "NO_MATCH" if "NO_MATCH" in p_use else "REVIEW"
            if top_id in ("REVIEW", "NO_MATCH"):
                sel, abst = top_id, True
            elif top_p < flat_th:
                sel, abst = fb, True
            else:
                sel, abst = top_id, False
        preds.append(sel)
        records.append(
            {
                "case_id": c.case_id,
                "group_id": c.group_id,
                "dialect": c.dialect,
                "domain": c.domain,
                "is_ood": c.is_ood,
                "tags": list(c.tags),
                "gold_id": c.gold_id,
                "selected_id": sel,
                "abstained": abst,
                "probabilities": p_use,
                "schema_error": False,
            }
        )
        if c.gold_id is not None and sel != c.gold_id:
            failures.append(
                {
                    "case_id": c.case_id,
                    "domain": c.domain,
                    "dialect": c.dialect,
                    "tags": list(c.tags),
                    "raw_text": c.state.raw_text,
                    "gold_id": c.gold_id,
                    "selected_id": sel,
                    "abstained": abst,
                    "top_prob": round(max(p_use.values()), 4),
                }
            )
    metrics = {
        "overall": compute_slice_metrics(records),
        "by_dialect": {
            d: compute_slice_metrics([r for r in records if r["dialect"] == d])
            for d in ("msa", "yemeni", "mixed")
        },
        "by_domain": {
            d: compute_slice_metrics([r for r in records if r["domain"] == d])
            for d in ("mcp_routing", "silent_exec", "doc_triage", "ood_abstention")
        },
        "by_tag": {
            t: compute_slice_metrics([r for r in records if t in r["tags"]])
            for t in ("negation", "minimal_pair", "arabic_digits", "opt_2", "opt_5", "opt_10")
            if any(t in r["tags"] for r in records)
        },
    }
    return metrics, preds, failures


def dev_composite(m: dict[str, Any]) -> float:
    ov = m["overall"]
    ood_acc = m["by_domain"]["ood_abstention"]["accuracy"]
    in_dom = [m["by_domain"][d]["accuracy"] for d in ("mcp_routing", "silent_exec", "doc_triage")]
    in_acc = float(np.mean(in_dom))
    return float(0.45 * ov["macro_f1"] + 0.30 * ood_acc + 0.25 * in_acc - 0.05 * ov["nll"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="oddadmix/laya-arabic")
    parser.add_argument("--revision", default="7384800a1b6ff108cb9b5ecb44b7d1e3fcb27ba9")
    parser.add_argument("--mode", choices=["head_only", "lora", "zero_shot"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-file", default="data/splits_v02/train.jsonl")
    parser.add_argument("--dev-file", default="data/splits_v02/dev.jsonl")
    parser.add_argument("--cal-file", default="data/splits_v02/calibration.jsonl")
    parser.add_argument("--frozen-a-file", default="data/hasm_eval_ar_v01.jsonl")
    parser.add_argument("--suite-b-file", default=None)
    parser.add_argument("--export-merged", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model_dir = snapshot_download(args.repo_id, revision=args.revision)
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    from rl_agent_api import RLAgent
    from rl_common import QTYPES, build_sequence, collate_items

    agent = RLAgent(model_dir, device=str(device))
    model = agent.model
    tok = agent.tok  # Strictly oddadmix/laya-arabic's OWN tokenizer
    vocab_size = int(getattr(model.encoder.config, "vocab_size", tok.vocab_size))
    model.encoder.config.reference_compile = False
    cfg = agent.cfg
    max_len = int(cfg.get("max_len", 512))
    head_max_len = int(cfg.get("head_max_len", 256))

    train_cases = load_cases(args.train_file)
    dev_cases = load_cases(args.dev_file)
    cal_cases = load_cases(args.cal_file)
    frozen_a = load_cases(args.frozen_a_file)

    def encode_case(case: DecisionCase, use_max_len: int = 512) -> dict[str, Any]:
        qtype_str = case.task_type.value
        crit = {o.id: o.label for o in case.candidates}
        if qtype_str == "score":
            crit_q: Any = [o.label for o in case.candidates]
        else:
            crit_q = crit
        q = {"t": qtype_str, "ins": case.criterion, "crit": crit_q}
        seq, markers = build_sequence(tok, case.state.raw_text, q, min(max_len, use_max_len), head_max_len)
        return {
            "ids": seq,
            "markers": markers,
            "qtype": QTYPES[qtype_str],
            "target": [0.0] * len(markers),
            "label": -1,
            "episode": 0,
            "ep_step": 0,
            "ep_len": 1,
            "src": "hasm",
        }

    def predict_probs(cases: list[DecisionCase], use_max_len: int = 512) -> tuple[list[dict[str, float]], dict[str, Any]]:
        model.eval()
        out_probs: list[dict[str, float]] = []
        inf_times: list[float] = []
        opt_lat: dict[str, list[float]] = defaultdict(list)
        cold_ms = 0.0
        with torch.no_grad():
            for i, c in enumerate(cases):
                t0 = time.perf_counter()
                item = encode_case(c, use_max_len=use_max_len)
                b = collate_items([[item]], tok.pad_token_id)
                assert_token_ids_in_vocab(b["input_ids"], vocab_size, context=f"eval:{c.case_id}")
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    logits, _ = model(
                        b["input_ids"].to(device),
                        b["attention_mask"].to(device),
                        b["marker_pos"].to(device),
                        b["marker_mask"].to(device),
                        b["qtype"].to(device),
                    )
                k = len(item["markers"])
                z = logits[0, :k].float().cpu().numpy()
                p = np.exp(z - z.max())
                p = p / p.sum()
                dt = (time.perf_counter() - t0) * 1000.0
                if i == 0:
                    cold_ms = dt
                else:
                    inf_times.append(dt)
                    if len(c.candidates) in (2, 5, 10):
                        opt_lat[f"opt_{len(c.candidates)}"].append(dt)
                cids = [o.id for o in c.candidates]
                out_probs.append({cid: float(val) for cid, val in zip(cids[:k], p[: len(cids)])})
        timing = {
            "cold_ms": round(cold_ms, 3),
            "inf_p50": round(float(np.percentile(inf_times, 50)), 4) if inf_times else 0.0,
            "inf_p95": round(float(np.percentile(inf_times, 95)), 4) if inf_times else 0.0,
            "by_option_count": {
                k: {"p50": round(float(np.percentile(v, 50)), 4), "p95": round(float(np.percentile(v, 95)), 4)}
                for k, v in opt_lat.items()
            },
        }
        return out_probs, timing

    lora_targets: list[str] = []
    train_seconds = 0.0
    best_epoch = 0
    best_dev_comp = -1e9
    epoch_history: list[dict[str, Any]] = []

    if args.mode in ("head_only", "lora"):
        t_train = time.time()
        # Freeze everything first
        for p in model.parameters():
            p.requires_grad = False
        # Unfreeze decision head (everything NOT under encoder.)
        head_params = []
        for n, p in model.named_parameters():
            if not n.startswith("encoder."):
                p.requires_grad = True
                head_params.append(p)

        lora_params = []
        if args.mode == "lora":
            from peft import LoraConfig, get_peft_model

            lin_names = sorted({n.split(".")[-1] for n, m in model.encoder.named_modules() if isinstance(m, nn.Linear)})
            lora_targets = [x for x in ("Wqkv", "Wo", "query", "key", "value", "q_proj", "k_proj", "v_proj", "o_proj") if x in lin_names]
            if not lora_targets:
                lora_targets = lin_names[:2]
            lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=lora_targets, bias="none")
            model.encoder = get_peft_model(model.encoder, lcfg)
            lora_params = [p for p in model.encoder.parameters() if p.requires_grad]

        param_groups = [{"params": head_params, "lr": args.head_lr}]
        if lora_params:
            param_groups.append({"params": lora_params, "lr": args.lr or 1.5e-4})

        optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
        steps_per_ep = max(1, math.ceil(len(train_cases) / max(1, args.grad_accum)))
        total_steps = steps_per_ep * args.epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

        best_state: dict[str, Any] | None = None
        for ep in range(1, args.epochs + 1):
            model.train()
            order = list(train_cases)
            random.shuffle(order)
            optimizer.zero_grad()
            ep_loss = 0.0
            n_used = 0
            for idx, c in enumerate(order):
                item = encode_case(c, use_max_len=512)
                cids = [o.id for o in c.candidates]
                if len(item["markers"]) != len(cids):
                    continue
                b = collate_items([[item]], tok.pad_token_id)
                assert_token_ids_in_vocab(b["input_ids"], vocab_size, context=f"train:{c.case_id}")
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    logits, _ = model(
                        b["input_ids"].to(device),
                        b["attention_mask"].to(device),
                        b["marker_pos"].to(device),
                        b["marker_mask"].to(device),
                        b["qtype"].to(device),
                    )
                    z = logits[0, : len(cids)]
                    if c.is_ood:
                        if c.gold_id in cids:
                            g_idx = cids.index(c.gold_id)
                            loss = 1.25 * F.cross_entropy(z.unsqueeze(0), torch.tensor([g_idx], device=device))
                        else:
                            log_p = F.log_softmax(z, dim=-1)
                            unif = torch.full_like(log_p, 1.0 / len(cids))
                            loss = F.kl_div(log_p, unif, reduction="batchmean")
                    else:
                        g_idx = cids.index(c.gold_id)
                        loss = F.cross_entropy(z.unsqueeze(0), torch.tensor([g_idx], device=device))
                    scaled_loss = loss / args.grad_accum
                scaled_loss.backward()
                ep_loss += float(loss.detach().cpu())
                n_used += 1
                if (idx + 1) % args.grad_accum == 0 or (idx + 1) == len(order):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()

            dev_p, _ = predict_probs(dev_cases, 512)
            dm, _, _ = score_dataset(dev_cases, dev_p, cal_cfg=None)
            comp = dev_composite(dm)
            rec = {
                "epoch": ep,
                "train_loss": round(ep_loss / max(1, n_used), 4),
                "dev_acc": round(dm["overall"]["accuracy"], 4),
                "dev_macro_f1": round(dm["overall"]["macro_f1"], 4),
                "dev_ood_acc": round(dm["by_domain"]["ood_abstention"]["accuracy"], 4),
                "dev_composite": round(comp, 4),
            }
            epoch_history.append(rec)
            print(f"[laya:{args.mode}:s{args.seed}] {rec}", flush=True)
            if comp > best_dev_comp:
                best_dev_comp = comp
                best_epoch = ep
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                    if (not k.startswith("encoder.")) or ("lora_" in k)
                }

        if best_state is not None:
            model.load_state_dict(best_state, strict=False)
        train_seconds = round(time.time() - t_train, 2)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    peak_vram_mb = (torch.cuda.max_memory_allocated() / (1024**2)) if device.type == "cuda" else 0.0

    # Fit K-aware calibration strictly on calibration.jsonl
    cal_probs, _ = predict_probs(cal_cases, 512)
    cal_cfg = fit_calibration_params(
        [probs_to_logits(p) for p in cal_probs],
        cal_cases,
        target_max_far=0.05,
        min_in_domain_coverage=0.80,
    )
    cal_cfg.save(out_dir / "calibration.json")

    # Single final evaluation on frozen Suite A (512 + 256 context ablation)
    test_probs_512, timing_512 = predict_probs(frozen_a, 512)
    test_probs_256, _ = predict_probs(frozen_a, 256)
    test_metrics_cal, test_preds_cal, test_fails = score_dataset(frozen_a, test_probs_512, cal_cfg=cal_cfg)
    test_metrics_uncal, _, _ = score_dataset(frozen_a, test_probs_512, cal_cfg=None)
    test_metrics_256, _, _ = score_dataset(frozen_a, test_probs_256, cal_cfg=cal_cfg)
    test_metrics_cal["timing_ms"] = timing_512
    test_metrics_cal["context_ablation"] = {
        "max_len_256_acc": round(test_metrics_256["overall"]["accuracy"], 4),
        "max_len_512_acc": round(test_metrics_cal["overall"]["accuracy"], 4),
    }

    # Optional full Suite B evaluation
    suite_b_res: dict[str, Any] = {}
    if args.suite_b_file and Path(args.suite_b_file).exists():
        sb = load_suite_b_slices(args.suite_b_file)
        for sl in ("native_arabic", "openjev_translated"):
            sb_cases = sb[sl]["cases"]
            sb_probs, _ = predict_probs(sb_cases, 512)
            golds, preds = [], []
            by_t: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"g": [], "p": []})
            for c, p in zip(sb_cases, sb_probs):
                top = max(p.items(), key=lambda x: x[1])[0]
                golds.append(c.gold_id)
                preds.append(top)
                by_t[c.task_type.value]["g"].append(c.gold_id)
                by_t[c.task_type.value]["p"].append(top)
            suite_b_res[sl] = {
                "n": len(sb_cases),
                "accuracy": round(accuracy(golds, preds), 4),
                "by_type": {t: {"n": len(v["g"]), "accuracy": round(accuracy(v["g"], v["p"]), 4)} for t, v in sorted(by_t.items())},
            }

    result = {
        "track": "track1_laya_arabic",
        "mode": args.mode,
        "seed": args.seed,
        "telemetry": {
            "trainable_params": trainable_params,
            "total_params": total_params,
            "target_modules": lora_targets,
            "best_epoch": best_epoch,
            "best_dev_composite": round(best_dev_comp, 4) if best_epoch > 0 else None,
            "peak_vram_mb": round(peak_vram_mb, 1),
            "train_seconds": train_seconds,
            "vocab_size": vocab_size,
            "epoch_history": epoch_history,
        },
        "suite_a_cal": test_metrics_cal,
        "suite_a_uncal": test_metrics_uncal,
        "suite_a_preds_cal": test_preds_cal,
        "suite_b": suite_b_res,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out_dir / "failure_cases.jsonl", "w", encoding="utf-8") as fh:
        for f in test_fails[:25]:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")

    if args.export_merged and args.mode in ("head_only", "lora"):
        merged_dir = out_dir / "merged_model"
        merged_dir.mkdir(parents=True, exist_ok=True)
        if args.mode == "lora" and hasattr(model.encoder, "merge_and_unload"):
            model.encoder = model.encoder.merge_and_unload()
        from safetensors.torch import save_file
        save_file(model.state_dict(), str(merged_dir / "model.safetensors"))
        shutil.copy2(Path(model_dir) / "rl_agent_config.json", merged_dir / "rl_agent_config.json")
        shutil.copy2(Path(model_dir) / "rl_common.py", merged_dir / "rl_common.py")
        shutil.copy2(Path(model_dir) / "rl_agent_api.py", merged_dir / "rl_agent_api.py")
        shutil.copytree(Path(model_dir) / "tokenizer", merged_dir / "tokenizer", dirs_exist_ok=True)
        shutil.copy2(out_dir / "calibration.json", merged_dir / "calibration.json")
        (merged_dir / "encoder").mkdir(exist_ok=True)
        shutil.copy2(Path(model_dir) / "encoder" / "config.json", merged_dir / "encoder" / "config.json")
        print(f"Exported merged checkpoint to {merged_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
