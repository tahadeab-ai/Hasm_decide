"""Track 2 training script: SILMA ~100M Mobile Track.

Strictly pairs silma-ai/silma-embedding-matryoshka-v0.1 with ITS OWN tokenizer,
asserts every token ID is in-bounds on CPU before CUDA, trains Head-Only or LoRA
with OOD-aware loss, selects best epoch strictly on dev.jsonl, and fits K-aware
calibration strictly on calibration.jsonl.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from eval.metrics import accuracy
from eval.run_eval import load_cases
from eval.suite_b_parser import load_suite_b_slices
from hasm_decide.contracts import DecisionCase
from hasm_decide.policy.calibration import fit_calibration_params
from hasm_decide.training import assert_token_ids_in_vocab
from hasm_decide.training.train_laya_track import dev_composite, probs_to_logits, score_dataset


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder-id", default="silma-ai/silma-embedding-matryoshka-v0.1")
    parser.add_argument("--mode", choices=["head_only", "lora"], required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-file", default="data/splits_v02/train.jsonl")
    parser.add_argument("--dev-file", default="data/splits_v02/dev.jsonl")
    parser.add_argument("--cal-file", default="data/splits_v02/calibration.jsonl")
    parser.add_argument("--frozen-a-file", default="data/hasm_eval_ar_v01.jsonl")
    parser.add_argument("--suite-b-file", default=None)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    # STRICT: load tokenizer from the EXACT SAME SILMA repo as encoder!
    tok = AutoTokenizer.from_pretrained(args.encoder_id)
    enc = AutoModel.from_pretrained(args.encoder_id)
    vocab_size = int(enc.config.vocab_size)
    hidden = int(enc.config.hidden_size)

    lora_targets: list[str] = []
    if args.mode == "lora":
        from peft import LoraConfig, get_peft_model

        lin_names = sorted({n.split(".")[-1] for n, m in enc.named_modules() if isinstance(m, nn.Linear)})
        lora_targets = [x for x in ("query", "key", "value", "q_proj", "k_proj", "v_proj") if x in lin_names]
        if not lora_targets:
            lora_targets = lin_names[:2]
        enc = get_peft_model(
            enc,
            LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=lora_targets, bias="none"),
        )
    else:
        for p in enc.parameters():
            p.requires_grad = False

    class MobileDecisionScorer(nn.Module):
        def __init__(self, encoder: nn.Module, dim: int) -> None:
            super().__init__()
            self.enc = encoder
            self.proj = nn.Sequential(
                nn.Linear(dim * 3, dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(dim, 1),
            )

        def forward_case(self, state_txt: str, cand_txts: list[str], max_len: int = 256) -> torch.Tensor:
            s_inp = tok(state_txt, return_tensors="pt", truncation=True, max_length=max_len, padding=True)
            c_inp = tok(cand_txts, return_tensors="pt", truncation=True, max_length=96, padding=True)
            assert_token_ids_in_vocab(s_inp["input_ids"], vocab_size, context="silma:state")
            assert_token_ids_in_vocab(c_inp["input_ids"], vocab_size, context="silma:cands")
            s_inp = {k: v.to(device) for k, v in s_inp.items()}
            c_inp = {k: v.to(device) for k, v in c_inp.items()}
            s_vec = self.enc(**s_inp).last_hidden_state[:, 0, :]
            c_vecs = self.enc(**c_inp).last_hidden_state[:, 0, :]
            s_exp = s_vec.expand(c_vecs.size(0), -1)
            feats = torch.cat([s_exp, c_vecs, torch.abs(s_exp - c_vecs)], dim=-1)
            return self.proj(feats).squeeze(-1)

    model = MobileDecisionScorer(enc, hidden).to(device)
    train_cases = load_cases(args.train_file)
    dev_cases = load_cases(args.dev_file)
    cal_cases = load_cases(args.cal_file)
    frozen_a = load_cases(args.frozen_a_file)

    def predict_probs(cases: list[DecisionCase]) -> tuple[list[dict[str, float]], dict[str, Any]]:
        model.eval()
        out_p: list[dict[str, float]] = []
        inf_t: list[float] = []
        cold = 0.0
        with torch.no_grad():
            for i, c in enumerate(cases):
                t0 = time.perf_counter()
                c_txts = [f"{o.id}: {o.label}" for o in c.candidates]
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                    lg = model.forward_case(c.state.raw_text, c_txts).float().cpu().numpy()
                pr = np.exp(lg - lg.max())
                pr = pr / pr.sum()
                dt = (time.perf_counter() - t0) * 1000.0
                if i == 0:
                    cold = dt
                else:
                    inf_t.append(dt)
                out_p.append({o.id: float(p) for o, p in zip(c.candidates, pr)})
        return out_p, {
            "cold_ms": round(cold, 3),
            "inf_p50": round(float(np.percentile(inf_t, 50)), 4) if inf_t else 0.0,
            "inf_p95": round(float(np.percentile(inf_t, 95)), 4) if inf_t else 0.0,
        }

    head_params = list(model.proj.parameters())
    lora_params = [p for p in model.enc.parameters() if p.requires_grad]
    pg = [{"params": head_params, "lr": args.head_lr}]
    if lora_params:
        pg.append({"params": lora_params, "lr": args.lr or 2e-4})
    opt = torch.optim.AdamW(pg, weight_decay=0.01)
    steps_per_ep = max(1, math.ceil(len(train_cases) / max(1, args.grad_accum)))
    sched = get_cosine_schedule_with_warmup(opt, int(0.1 * steps_per_ep * args.epochs), steps_per_ep * args.epochs)

    t_train = time.time()
    best_dev_comp = -1e9
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    for ep in range(1, args.epochs + 1):
        model.train()
        order = list(train_cases)
        random.shuffle(order)
        opt.zero_grad()
        ep_loss = 0.0
        for idx, c in enumerate(order):
            c_txts = [f"{o.id}: {o.label}" for o in c.candidates]
            cids = [o.id for o in c.candidates]
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(device.type == "cuda")):
                z = model.forward_case(c.state.raw_text, c_txts)
                if c.is_ood and c.gold_id in cids:
                    g_idx = cids.index(c.gold_id)
                    loss = 1.25 * F.cross_entropy(z.unsqueeze(0), torch.tensor([g_idx], device=device))
                elif c.is_ood:
                    lp = F.log_softmax(z, dim=-1)
                    loss = F.kl_div(lp, torch.full_like(lp, 1.0 / len(cids)), reduction="batchmean")
                else:
                    g_idx = cids.index(c.gold_id)
                    loss = F.cross_entropy(z.unsqueeze(0), torch.tensor([g_idx], device=device))
                (loss / args.grad_accum).backward()
            ep_loss += float(loss.detach().cpu())
            if (idx + 1) % args.grad_accum == 0 or (idx + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()

        dp, _ = predict_probs(dev_cases)
        dm, _, _ = score_dataset(dev_cases, dp, cal_cfg=None)
        comp = dev_composite(dm)
        rec = {
            "epoch": ep,
            "train_loss": round(ep_loss / len(order), 4),
            "dev_acc": round(dm["overall"]["accuracy"], 4),
            "dev_macro_f1": round(dm["overall"]["macro_f1"], 4),
            "dev_ood_acc": round(dm["by_domain"]["ood_abstention"]["accuracy"], 4),
            "dev_composite": round(comp, 4),
        }
        history.append(rec)
        print(f"[silma:{args.mode}:s{args.seed}] {rec}", flush=True)
        if comp > best_dev_comp:
            best_dev_comp = comp
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "proj." in k or "lora_" in k}

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    train_sec = round(time.time() - t_train, 2)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    vram = (torch.cuda.max_memory_allocated() / (1024**2)) if device.type == "cuda" else 0.0

    cal_p, _ = predict_probs(cal_cases)
    cal_cfg = fit_calibration_params(
        [probs_to_logits(p) for p in cal_p], cal_cases, target_max_far=0.05, min_in_domain_coverage=0.80
    )
    cal_cfg.save(out_dir / "calibration.json")

    test_p, timing = predict_probs(frozen_a)
    tm_cal, t_preds_cal, t_fails = score_dataset(frozen_a, test_p, cal_cfg=cal_cfg)
    tm_cal["timing_ms"] = timing

    suite_b_res: dict[str, Any] = {}
    if args.suite_b_file and Path(args.suite_b_file).exists():
        sb = load_suite_b_slices(args.suite_b_file)
        for sl in ("native_arabic", "openjev_translated"):
            sb_cases = sb[sl]["cases"]
            sb_probs, _ = predict_probs(sb_cases)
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

    res = {
        "track": "track2_silma_100m",
        "mode": args.mode,
        "seed": args.seed,
        "telemetry": {
            "trainable_params": trainable,
            "total_params": total,
            "target_modules": lora_targets,
            "best_epoch": best_epoch,
            "best_dev_composite": round(best_dev_comp, 4),
            "peak_vram_mb": round(vram, 1),
            "train_seconds": train_sec,
            "vocab_size": vocab_size,
            "epoch_history": history,
        },
        "suite_a_cal": tm_cal,
        "suite_a_preds_cal": t_preds_cal,
        "suite_b": suite_b_res,
    }
    (out_dir / "result.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out_dir / "failure_cases.jsonl", "w", encoding="utf-8") as fh:
        for f in t_fails[:25]:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")
    torch.save(best_state, out_dir / "adapter_head.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
