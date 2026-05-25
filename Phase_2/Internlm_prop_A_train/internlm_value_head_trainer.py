#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Filename   : internlm_value_head_trainer.py
# Description: Phase II Proposition A — multi-task fine-tuning of InternLM2.5-StepProver
#              with a value head that learns to estimate proof-state solvability.
#              Jointly optimises a language-modelling loss on tactics and a weighted
#              MSE loss on solvability labels (L_total = L_CLM + λ * L_MSE).
#
# Dependencies: torch, transformers, peft

import os
import json
import math
import random
import time
import argparse
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_cosine_schedule_with_warmup,
)

# LoRA support — optional but required to fit within 32 GB VRAM
try:
    from peft import LoraConfig, get_peft_model, TaskType
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


class ValueHead(nn.Module):
    """
    Two-layer MLP that maps the last prompt-token hidden state to a scalar
    solvability estimate v ∈ [0,1] for the current proof state.
    """

    def __init__(self, hidden_size: int, intermediate_size: int = 512):
        super().__init__()
        self.W1 = nn.Linear(hidden_size, intermediate_size)
        self.W2 = nn.Linear(intermediate_size, 1)
        # Initialise near 0.5 so early training is well-behaved
        nn.init.normal_(self.W1.weight, std=0.01)
        nn.init.zeros_(self.W1.bias)
        nn.init.normal_(self.W2.weight, std=0.01)
        nn.init.constant_(self.W2.bias, 0.0)

    def forward(self, ht: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.W1(ht))
        return torch.sigmoid(self.W2(x)).squeeze(-1)   # [batch]


def build_prompt_for_training(state_pp: str) -> str:
    """
    Matches the inference prompt format so hidden representations are consistent
    between training and evaluation.
    """
    sp = (state_pp or "").strip()
    if len(sp) > 3000:
        sp = sp[:3000] + "\n[TRUNCATED]"
    return (
        "You are proving a Lean 4 theorem.\n"
        "Return exactly one next tactic.\n"
        "Do not explain.\n"
        "Do not use code fences.\n"
        "Do not output multiple tactics.\n\n"
        "STATE:\n"
        f"{sp}\n\n"
        "PREVIOUS_TACTICS:\nNone\n\n"
        "NEXT_TACTIC:\n"
    )


@dataclass
class TrainingExample:
    prompt: str           # full prompt string fed to the tokeniser
    tactic: str           # ground-truth tactic  (LM target)
    value_label: float    # 1.0 (positive) or 0.0 (negative)
    weight: float = 1.0   # per-sample MSE weight (negatives get higher weight)


def load_negatives_from_traces(
    trace_dir: str,
    n_needed: int,
    rng: random.Random,
) -> List[str]:
    """
    Collects real failed proof states from beam search traces as hard negatives.
    Only theorems that were NOT proved contribute states, ensuring they are genuinely
    unsolvable within the search budget.
    """
    if not trace_dir or not os.path.isdir(trace_dir):
        print(f"[data] trace_dir not found: {trace_dir!r}  → no real negatives")
        return []

    failed_states: List[str] = []
    files = [f for f in os.listdir(trace_dir) if f.endswith(".json")]
    rng.shuffle(files)

    for fname in files:
        if len(failed_states) >= n_needed * 3:   # collect 3× to allow dedup
            break
        try:
            with open(os.path.join(trace_dir, fname), "r", encoding="utf-8") as f:
                trace = json.load(f)
        except Exception:
            continue

        final_status = trace.get("final", {}).get("status", "")
        # Only use traces where the theorem was NOT proved — these states are genuinely hard
        if final_status == "proved":
            continue

        for step in trace.get("steps", []):
            for tried in step.get("expanded", []):
                for t in tried.get("tried", []):
                    kind = t.get("kind", "")
                    if kind in ("no_more_states", "timeout", "LeanError",
                                "no_progress_same_state", "duplicate_state"):
                        pass

        for step in trace.get("steps", []):
            for beam_info in step.get("expanded", []):
                sp = beam_info.get("state_pp", "")
                if sp and len(sp) > 10:
                    failed_states.append(sp)

    seen: Set[str] = set()
    unique: List[str] = []
    for s in failed_states:
        key = s[:200]
        if key not in seen:
            seen.add(key)
            unique.append(s)

    rng.shuffle(unique)
    print(f"[data] real failed states from traces: {len(unique)} unique")
    return unique


def load_training_examples(
    data_path: str,
    split: str = "train",
    max_examples: int = 20_000,
    neg_ratio: float = 0.50,
    neg_weight: float = 3.0,
    trace_dir: str = "",
    seed: int = 42,
) -> List[TrainingExample]:
    """
    Builds (prompt, tactic, value_label, weight) triples for multi-task training.
    Positives (label=1.0) come from verified traced proofs; negatives (label=0.0)
    from real failed beam search states, with synthetic goal-corrupted states as fallback.
    neg_weight applies a higher MSE gradient to negatives to counteract label imbalance.
    """
    rng = random.Random(seed)
    fp = os.path.join(data_path, f"{split}.json")
    print(f"[data] loading {fp} …")
    with open(fp, "r", encoding="utf-8") as f:
        data = json.load(f)

    positives: List[TrainingExample] = []
    _bad_tactics = {"sorry", "admit", "", "by", "exact?", "simp?"}

    for entry in data:
        for tt in entry.get("traced_tactics", []):
            sb  = (tt.get("state_before") or "").strip()
            tac = (tt.get("tactic")       or "").strip()
            if not sb or not tac or tac.lower() in _bad_tactics or len(tac) > 200:
                continue
            positives.append(TrainingExample(
                prompt=build_prompt_for_training(sb),
                tactic=tac,
                value_label=1.0,
                weight=1.0,
            ))

    rng.shuffle(positives)
    n_pos = int(max_examples * (1.0 - neg_ratio))
    positives = positives[:n_pos]
    print(f"[data] positives: {len(positives)}")

    n_neg = int(len(positives) * neg_ratio / max(1.0 - neg_ratio, 1e-6))
    negatives: List[TrainingExample] = []

    # Source 1: real failed states from beam search traces (preferred)
    real_failed = load_negatives_from_traces(trace_dir, n_neg, rng)
    real_used   = real_failed[:n_neg]
    for state_pp in real_used:
        negatives.append(TrainingExample(
            prompt=build_prompt_for_training(state_pp),
            tactic="sorry",   # dummy tactic — masked in LM loss
            value_label=0.0,
            weight=neg_weight,
        ))

    # Source 2: synthetic fallback when real traces are insufficient
    n_synthetic = max(0, n_neg - len(real_used))
    if n_synthetic > 0:
        print(f"[data] filling {n_synthetic} synthetic negatives (goal corruption)")
        _SUBS = [("= ", "≠ "), ("≤ ", "> "), ("∧", "∨"), ("→", "↔"), ("∃", "∀")]
        neg_seeds = rng.choices(positives, k=n_synthetic)
        for pos in neg_seeds:
            raw = pos.prompt.split("STATE:\n", 1)
            if len(raw) < 2:
                continue
            state_pp = raw[1].split("\n\nPREVIOUS_TACTICS")[0].strip()
            lines, modified = state_pp.split("\n"), False
            result = []
            for line in lines:
                if "⊢" in line and not modified:
                    pre, goal = line.split("⊢", 1)
                    goal = f"¬ ({goal.strip()})"
                    for src, tgt in _SUBS:
                        if src in goal:
                            goal = goal.replace(src, tgt, 1)
                            break
                    result.append(f"{pre}⊢ {goal}")
                    modified = True
                else:
                    result.append(line)
            negatives.append(TrainingExample(
                prompt=build_prompt_for_training("\n".join(result)),
                tactic="sorry",
                value_label=0.0,
                weight=neg_weight,
            ))

    print(
        f"[data] negatives: {len(negatives)}"
        f" (real={len(real_used)}, synthetic={n_synthetic})"
    )
    examples = positives + negatives
    rng.shuffle(examples)
    print(f"[data] total={len(examples)}  neg_weight={neg_weight}")
    return examples


class ProofStateDataset(Dataset):
    def __init__(
        self,
        examples: List[TrainingExample],
        tokenizer,
        max_prompt_len: int = 768,
        max_tactic_len: int = 64,
    ):
        self.examples     = examples
        self.tokenizer    = tokenizer
        self.max_prompt   = max_prompt_len
        self.max_tactic   = max_tactic_len

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ex = self.examples[idx]

        prompt_ids = self.tokenizer(
            ex.prompt,
            max_length=self.max_prompt,
            truncation=True,
            add_special_tokens=True,
        )["input_ids"]

        tactic_ids = self.tokenizer(
            ex.tactic + self.tokenizer.eos_token,
            max_length=self.max_tactic,
            truncation=True,
            add_special_tokens=False,
        )["input_ids"]

        input_ids = prompt_ids + tactic_ids

        # LM labels: prompt tokens are masked; negatives suppress the policy loss entirely
        if ex.value_label >= 0.5:
            # Positive: supervise on tactic tokens only
            labels = [-100] * len(prompt_ids) + tactic_ids
        else:
            # Negative: no policy supervision — only the value head trains on these
            labels = [-100] * len(input_ids)

        return {
            "input_ids":   torch.tensor(input_ids, dtype=torch.long),
            "labels":      torch.tensor(labels,    dtype=torch.long),
            "value_label": torch.tensor(ex.value_label, dtype=torch.float32),
            "value_weight": torch.tensor(getattr(ex, "weight", 1.0), dtype=torch.float32),
            "prompt_len":  len(prompt_ids),
        }


def _collate_fn(batch: List[Dict], pad_id: int) -> Dict[str, Any]:
    max_len = max(b["input_ids"].size(0) for b in batch)
    bs      = len(batch)

    input_ids     = torch.full((bs, max_len), pad_id,  dtype=torch.long)
    labels        = torch.full((bs, max_len), -100,    dtype=torch.long)
    attn_mask     = torch.zeros((bs, max_len),          dtype=torch.long)
    value_labels  = torch.zeros(bs,                     dtype=torch.float32)
    value_weights = torch.ones(bs,                      dtype=torch.float32)
    prompt_lens   = []

    for i, b in enumerate(batch):
        slen = b["input_ids"].size(0)
        input_ids[i,  :slen] = b["input_ids"]
        labels[i,     :slen] = b["labels"]
        attn_mask[i,  :slen] = 1
        value_labels[i]      = b["value_label"]
        value_weights[i]     = b.get("value_weight", torch.tensor(1.0))
        prompt_lens.append(b["prompt_len"])

    return {
        "input_ids":    input_ids,
        "labels":       labels,
        "attention_mask": attn_mask,
        "value_labels": value_labels,
        "value_weights": value_weights,
        "prompt_lens":  prompt_lens,
    }


def _get_hidden_size(model) -> int:
    cfg = getattr(model, "config", None)
    if cfg is None:
        raise ValueError("Cannot find model.config.")
    for attr in ("hidden_size", "d_model", "n_embd"):
        v = getattr(cfg, attr, None)
        if isinstance(v, int):
            return v
    raise ValueError("Cannot infer hidden_size from model config.")


def _detect_lora_target_modules(model) -> List[str]:
    """
    Auto-detects linear layer name suffixes for LoRA injection.
    Handles InternLM2 fused attention (wqkv, wo) and standard LLaMA-style projections,
    falling back to all linear layers if neither naming convention is found.
    """
    all_names: Set[str] = {
        name.split(".")[-1]
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
    }

    # InternLM2 / InternLM2.5 fused attention
    internlm2_attn = {"wqkv", "wo"}
    if internlm2_attn.issubset(all_names):
        targets = sorted(internlm2_attn)
        print(f"[lora] detected InternLM2 attention modules: {targets}")
        return targets

    # Standard LLaMA / Mistral / Qwen-style
    standard_attn = {"q_proj", "k_proj", "v_proj", "o_proj"}
    if standard_attn.issubset(all_names):
        targets = sorted(standard_attn)
        print(f"[lora] detected standard attention modules: {targets}")
        return targets

    # Generic fallback: inject into every Linear layer
    targets = sorted(all_names)
    print(f"[lora] fallback – injecting into all linear layers ({len(targets)} types)")
    return targets


def build_model(
    model_id: str,
    use_lora: bool,
    lora_rank: int,
    lora_alpha: int,
) -> Tuple[Any, Any, ValueHead]:
    """
    Returns (tokenizer, base_model, value_head).
    base_model is LoRA-wrapped when peft is available, otherwise frozen.
    value_head is always randomly initialised and fully trainable.
    """
    print(f"[model] loading {model_id} …")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    # Hidden states are needed to extract the last prompt-token representation
    if hasattr(base, "config"):
        base.config.output_hidden_states = True

    # Gradient checkpointing trades compute for activation memory; essential for 7B on V100-32GB
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        print("[model] gradient checkpointing enabled")

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if use_lora and PEFT_AVAILABLE:
        target_modules = _detect_lora_target_modules(base)
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=target_modules,
        )
        base = get_peft_model(base, lora_cfg)
        base.print_trainable_parameters()
        print(f"[model] LoRA enabled  rank={lora_rank}  alpha={lora_alpha}")
    elif use_lora and not PEFT_AVAILABLE:
        print("[WARN] --use-lora requested but peft not installed.")
        print("       Run:  pip install peft --break-system-packages")
        print("       Falling back: backbone frozen, value head only.")
        for p in base.parameters():
            p.requires_grad_(False)
    else:
        # Value-head-only mode: freeze the backbone entirely
        for p in base.parameters():
            p.requires_grad_(False)
        print("[model] backbone frozen – training value head only")

    hidden_size = _get_hidden_size(base)
    value_head  = ValueHead(hidden_size, intermediate_size=512)
    device      = next(base.parameters()).device
    value_head  = value_head.to(device=device, dtype=torch.float32)

    n_trainable = sum(
        p.numel() for p in list(base.parameters()) + list(value_head.parameters())
        if p.requires_grad
    )
    print(f"[model] hidden_size={hidden_size}  trainable_params={n_trainable:,}")
    return tokenizer, base, value_head


def run_epoch(
    base_model,
    value_head: ValueHead,
    dataloader: DataLoader,
    optimizer,
    scheduler,
    lambda_value: float,
    grad_clip: float,
    grad_accum: int,
    device: torch.device,
    epoch: int,
    log_every: int = 100,
) -> Dict[str, float]:
    """Runs one training epoch optimising the joint L_CLM + λ * L_MSE objective."""

    base_model.train()
    value_head.train()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sum_loss = sum_lm = sum_mse = 0.0
    n_steps  = 0
    optimizer.zero_grad()

    for step, batch in enumerate(dataloader):
        input_ids   = batch["input_ids"].to(device)
        labels      = batch["labels"].to(device)
        attn_mask   = batch["attention_mask"].to(device)
        val_labels  = batch["value_labels"].to(device)
        prompt_lens = batch["prompt_lens"]

        outputs = base_model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            labels=labels,
            output_hidden_states=True,
            return_dict=True,
        )
        lm_loss = outputs.loss   # masked cross-entropy on tactic tokens

        # Hidden state at the last prompt-token position — the representation
        # the model holds just before predicting the first tactic token
        all_hidden: torch.Tensor = outputs.hidden_states[-1]   # [B, T, H]

        ht_rows = []
        for i, pl in enumerate(prompt_lens):
            idx = min(int(pl) - 1, all_hidden.size(1) - 1)
            ht_rows.append(all_hidden[i, idx, :])
        ht = torch.stack(ht_rows, dim=0).to(torch.float32)     # [B, H]

        v_pred      = value_head(ht)                             # [B]
        val_weights = batch["value_weights"].to(device).to(torch.float32)
        # Weighted MSE: negatives receive neg_weight× higher gradient to counteract
        # the model's tendency to predict high solvability for all states
        sq_err      = (v_pred - val_labels.to(torch.float32)) ** 2
        mse_loss    = (sq_err * val_weights).mean()

        total_loss = lm_loss + lambda_value * mse_loss

        (total_loss / grad_accum).backward()

        sum_loss += total_loss.item()
        sum_lm   += lm_loss.item()
        sum_mse  += mse_loss.item()
        n_steps  += 1

        if (step + 1) % grad_accum == 0:
            trainable = (
                [p for p in base_model.parameters() if p.requires_grad]
                + list(value_head.parameters())
            )
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if (step + 1) % log_every == 0:
            avg_n = max(n_steps, 1)
            print(
                f"  epoch={epoch}  step={step+1}/{len(dataloader)}"
                f"  loss={sum_loss/avg_n:.4f}"
                f"  lm={sum_lm/avg_n:.4f}"
                f"  mse={sum_mse/avg_n:.4f}"
                f"  lr={scheduler.get_last_lr()[0]:.2e}"
                f"  v_pred_mean={v_pred.detach().mean().item():.3f}"
            )

    # Flush remaining accumulation steps
    remaining = len(dataloader) % grad_accum
    if remaining > 0:
        trainable = (
            [p for p in base_model.parameters() if p.requires_grad]
            + list(value_head.parameters())
        )
        torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        optimizer.step()
        optimizer.zero_grad()

    avg = max(n_steps, 1)
    return {
        "loss":     sum_loss / avg,
        "lm_loss":  sum_lm   / avg,
        "mse_loss": sum_mse  / avg,
    }


def save_checkpoint(
    out_dir: str,
    tag: str,
    value_head: ValueHead,
    base_model,
    tokenizer,
    use_lora: bool,
) -> None:
    ckpt = os.path.join(out_dir, tag)
    os.makedirs(ckpt, exist_ok=True)

    # Always save value head
    vh_path = os.path.join(ckpt, "value_head.pt")
    torch.save(
        {
            "state_dict":        value_head.state_dict(),
            "hidden_size":       value_head.W1.in_features,
            "intermediate_size": value_head.W1.out_features,
        },
        vh_path,
    )
    print(f"[save] value head → {vh_path}")

    # Save LoRA adapter if applicable
    if use_lora and PEFT_AVAILABLE:
        base_model.save_pretrained(ckpt)
        tokenizer.save_pretrained(ckpt)
        print(f"[save] LoRA adapter → {ckpt}")


def main() -> None:
    """
    Entry point: builds the dataset and value-augmented model, runs training,
    and saves per-epoch and final checkpoints.
    """
    ap = argparse.ArgumentParser(
        description="Phase II-A: Value-Augmented fine-tuning of InternLM2.5-StepProver"
    )
    ap.add_argument("--data-path",    required=True,  help="Root of LeanDojo benchmark")
    ap.add_argument("--split",        default="train", choices=["train", "val"])
    ap.add_argument("--max-examples", type=int, default=20_000)
    ap.add_argument("--neg-ratio",    type=float, default=0.50,
                    help="Fraction of dataset that is negative examples (default 0.50)")
    ap.add_argument("--neg-weight",   type=float, default=3.0,
                    help="MSE loss weight for negative examples (default 3.0)")
    ap.add_argument("--trace-dir",    type=str,   default="",
                    help="Directory of model_04 trace JSONs for real negative states")
    ap.add_argument("--model-id",     default="internlm/internlm2_5-step-prover")
    ap.add_argument("--use-lora",     action="store_true", default=True)
    ap.add_argument("--lora-rank",    type=int, default=8)
    ap.add_argument("--lora-alpha",   type=int, default=16)
    ap.add_argument("--epochs",       type=int,   default=3)
    ap.add_argument("--batch-size",   type=int,   default=2)
    ap.add_argument("--grad-accum",   type=int,   default=8,
                    help="Effective batch = batch-size × grad-accum")
    ap.add_argument("--lr",           type=float, default=2e-4)
    ap.add_argument("--lambda-value", type=float, default=0.5,
                    help="λ in L_total = L_CLM + λ·L_MSE")
    ap.add_argument("--grad-clip",    type=float, default=1.0)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-prompt-len",  type=int, default=512)
    ap.add_argument("--max-tactic-len",  type=int, default=64)
    ap.add_argument("--seed",         type=int,   default=42)
    ap.add_argument("--out-dir",
                    default="checkpoints/internlm_propA_value")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    ts = lambda: time.strftime("%Y-%m-%d %H:%M:%S")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{ts()}] device={device}")
    print(f"[{ts()}] model={args.model_id}")
    print(f"[{ts()}] λ_value={args.lambda_value}  neg_ratio={args.neg_ratio}")

    examples = load_training_examples(
        args.data_path, args.split,
        args.max_examples, args.neg_ratio,
        neg_weight=args.neg_weight,
        trace_dir=args.trace_dir,
        seed=args.seed,
    )

    tokenizer, base_model, value_head = build_model(
        args.model_id, args.use_lora, args.lora_rank, args.lora_alpha
    )
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    dataset = ProofStateDataset(
        examples, tokenizer,
        max_prompt_len=args.max_prompt_len,
        max_tactic_len=args.max_tactic_len,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=lambda b: _collate_fn(b, pad_id),
    )
    print(f"[data] dataset={len(dataset)}  batches/epoch={len(loader)}")

    trainable = (
        [p for p in base_model.parameters() if p.requires_grad]
        + list(value_head.parameters())
    )
    optimizer    = AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total_steps  = (len(loader) // args.grad_accum) * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    scheduler    = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    print(f"[opt] total_steps={total_steps}  warmup={warmup_steps}")

    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        print(f"\n[{ts()}] ── Epoch {epoch}/{args.epochs} ──────────────────────")
        metrics = run_epoch(
            base_model, value_head, loader,
            optimizer, scheduler,
            lambda_value=args.lambda_value,
            grad_clip=args.grad_clip,
            grad_accum=args.grad_accum,
            device=device,
            epoch=epoch,
        )
        dt = time.time() - t0
        print(
            f"[{ts()}] epoch={epoch}"
            f"  loss={metrics['loss']:.4f}"
            f"  lm={metrics['lm_loss']:.4f}"
            f"  mse={metrics['mse_loss']:.4f}"
            f"  elapsed={dt:.0f}s"
        )
        metrics.update({"epoch": epoch, "elapsed_s": dt})
        history.append(metrics)

        save_checkpoint(
            args.out_dir, f"epoch_{epoch}",
            value_head, base_model, tokenizer, args.use_lora,
        )

    save_checkpoint(
        args.out_dir, "final",
        value_head, base_model, tokenizer, args.use_lora,
    )

    with open(os.path.join(args.out_dir, "training_history.json"), "w") as f:
        json.dump({"args": vars(args), "history": history}, f, indent=2)

    print(f"\n[{ts()}] Training complete.  Checkpoint → {args.out_dir}/final")


if __name__ == "__main__":
    main()
