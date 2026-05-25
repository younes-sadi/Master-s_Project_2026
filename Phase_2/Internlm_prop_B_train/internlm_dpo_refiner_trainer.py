#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Filename   : internlm_dpo_refiner_trainer.py
# Description: Phase II Proposition B — DPO fine-tuning of InternLM2.5-StepProver
#              as an error-conditioned refiner. The model learns to prefer a corrected
#              tactic over the failed tactic given the proof state and Lean 4 error message.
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

try:
    from peft import LoraConfig, get_peft_model, TaskType
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


# Segment markers inserted as plain text so they work with any tokeniser
# without requiring custom vocabulary additions.
SEG_STATE  = "<|seg_state|>"
SEG_FAILED = "<|seg_failed|>"
SEG_ERROR  = "<|seg_error|>"
SEG_TACTIC = "<|seg_tactic|>"


def build_refiner_prompt(
    state_pp:    str,
    failed_tac:  str,
    error_msg:   str,
    max_state:   int = 1800,
    max_error:   int = 300,
) -> str:
    """
    Builds the composite refiner input: state ⊕ failed_tactic ⊕ error_message.
    Segment markers separate the three parts so self-attention can distinguish
    the proof goal from the error context.
    """
    sp  = (state_pp  or "").strip()[:max_state]
    ft  = (failed_tac or "").strip()[:200]
    em  = (error_msg  or "").strip()[:max_error]
    # Normalise common Lean error prefixes to save tokens
    for prefix in ("error: ", "tactic '", "unknown identifier '",
                   "function expected", "type mismatch"):
        if em.lower().startswith(prefix):
            em = em[len(prefix):]
            break

    return (
        "You are correcting a failed Lean 4 proof step.\n"
        "Given the proof state, the tactic that failed, and the compiler error,\n"
        "return exactly one corrected tactic. Do not explain. No code fences.\n\n"
        f"{SEG_STATE}\n{sp}\n\n"
        f"{SEG_FAILED}\n{ft}\n\n"
        f"{SEG_ERROR}\n{em}\n\n"
        f"{SEG_TACTIC}\n"
    )


@dataclass
class DPOExample:
    prompt:    str    # composite prompt  (St + Tfailed + Emsg)
    chosen:    str    # Tcorrected  (tactic that actually worked)
    rejected:  str    # Tfailed     (the tactic that produced the error)


# Synthetic fallback errors for common tactic mistakes
_SYNTHETIC_ERRORS: List[Tuple[str, str]] = [
    ("exact h",       "unknown identifier 'h'"),
    ("apply h",       "unknown identifier 'h'"),
    ("rw [add_comm]", "rewrite tactic failed, did not find instance of the pattern"),
    ("simp [h]",      "unknown identifier 'h'"),
    ("linarith",      "linarith failed to find a contradiction"),
    ("omega",         "omega could not close the goal"),
    ("ring",          "ring failed to close the goal"),
    ("norm_num",      "norm_num failed to close the goal"),
    ("aesop",         "aesop failed to find a proof"),
    ("tauto",         "tauto failed"),
]


def _load_traces(trace_dir: str, rng: random.Random) -> List[Dict]:
    """Load all trace JSON files from a directory, shuffled."""
    if not trace_dir or not os.path.isdir(trace_dir):
        return []
    files = [f for f in os.listdir(trace_dir) if f.endswith(".json")]
    rng.shuffle(files)
    traces = []
    for fname in files:
        try:
            with open(os.path.join(trace_dir, fname), "r", encoding="utf-8") as f:
                traces.append(json.load(f))
        except Exception:
            continue
    return traces


def mine_dpo_examples_from_traces(
    trace_dir: str,
    rng: random.Random,
    max_examples: int = 20_000,
) -> List[DPOExample]:
    """
    Mines (state, failed_tactic, error_msg, correct_tactic) quadruples from
    beam search traces. For each proved theorem, LeanError entries at the same
    beam node as a successful tactic form natural DPO pairs.
    """
    traces   = _load_traces(trace_dir, rng)
    examples: List[DPOExample] = []
    seen:     Set[str]         = set()

    for trace in traces:
        if len(examples) >= max_examples:
            break

        final_status = trace.get("final", {}).get("status", "")
        if final_status != "proved":
            continue

        proved_proof: List[str] = trace.get("final", {}).get("proof", [])
        if not proved_proof:
            continue

        for step in trace.get("steps", []):
            if len(examples) >= max_examples:
                break

            for beam_info in step.get("expanded", []):
                tried_list = beam_info.get("tried", [])

                # Find the tactic that succeeded in this beam and appears in the proof
                correct_tac: Optional[str] = None
                for t in tried_list:
                    if t.get("kind") in ("TacticState", "ProofFinished") and t.get("ok"):
                        tac = t.get("tactic", "").strip()
                        if tac and tac in proved_proof:
                            correct_tac = tac
                            break
                # Fallback: any successful tactic in this beam
                if not correct_tac:
                    for t in tried_list:
                        if t.get("ok") and t.get("tactic", "").strip():
                            correct_tac = t["tactic"].strip()
                            break

                if not correct_tac:
                    continue

                state_pp = beam_info.get("state_pp", "").strip()
                if not state_pp:
                    continue

                # Pair each LeanError entry with the correct tactic at the same state
                for t in tried_list:
                    if t.get("kind") != "LeanError":
                        continue
                    failed_tac = t.get("tactic", "").strip()
                    error_msg  = t.get("error",  "").strip()
                    if not failed_tac or not error_msg:
                        continue
                    if failed_tac == correct_tac:
                        continue

                    dedup_key = f"{state_pp[:100]}|{failed_tac}|{correct_tac}"
                    if dedup_key in seen:
                        continue
                    seen.add(dedup_key)

                    examples.append(DPOExample(
                        prompt=build_refiner_prompt(state_pp, failed_tac, error_msg),
                        chosen=correct_tac,
                        rejected=failed_tac,
                    ))

    print(f"[data] mined {len(examples)} DPO examples from traces")
    return examples


def build_synthetic_dpo_examples(
    data_path: str,
    split: str,
    n_needed: int,
    rng: random.Random,
) -> List[DPOExample]:
    """
    Fallback that builds DPO examples using synthetic error messages.
    Weaker than real kernel errors but ensures the model sees the composite
    input format when real pairs are insufficient.
    """
    fp = os.path.join(data_path, f"{split}.json")
    with open(fp, "r", encoding="utf-8") as f:
        data = json.load(f)

    pool: List[Tuple[str, str]] = []
    bad  = {"sorry", "admit", "", "by"}
    for entry in data:
        for tt in entry.get("traced_tactics", []):
            sb  = (tt.get("state_before") or "").strip()
            tac = (tt.get("tactic")       or "").strip()
            if sb and tac and tac.lower() not in bad and len(tac) <= 200:
                pool.append((sb, tac))

    rng.shuffle(pool)
    examples: List[DPOExample] = []
    for sb, tac in pool[:n_needed]:
        failed_tac, error_msg = rng.choice(_SYNTHETIC_ERRORS)
        if failed_tac == tac:
            continue
        examples.append(DPOExample(
            prompt=build_refiner_prompt(sb, failed_tac, error_msg),
            chosen=tac,
            rejected=failed_tac,
        ))

    print(f"[data] synthetic DPO fallback: {len(examples)} examples")
    return examples


def load_real_pairs_from_json(json_path: str) -> List[DPOExample]:
    """Loads real DPO pairs collected by dpo_pair_collector.py."""
    if not json_path or not os.path.isfile(json_path):
        return []
    with open(json_path) as f:
        data = json.load(f)
    pairs = data.get("pairs", [])
    examples = []
    for p in pairs:
        sp  = (p.get("state_pp")       or "").strip()
        ft  = (p.get("failed_tactic")  or "").strip()
        em  = (p.get("error_msg")      or "").strip()
        ct  = (p.get("correct_tactic") or "").strip()
        if sp and ft and em and ct and ct != ft:
            examples.append(DPOExample(
                prompt=build_refiner_prompt(sp, ft, em),
                chosen=ct,
                rejected=ft,
            ))
    print(f"[data] loaded {len(examples)} real pairs from {json_path}")
    return examples


def load_dpo_examples(
    data_path:      str,
    split:          str,
    trace_dirs:     List[str],
    max_examples:   int,
    seed:           int,
    real_pairs_json: str = "",
) -> List[DPOExample]:
    """
    Assembles the DPO training set from three sources in priority order:
    real kernel error pairs, mined beam search traces, and synthetic fallback.
    """
    rng  = random.Random(seed)

    # Real pairs from collect_dpo_pairs.py are highest quality
    real: List[DPOExample] = load_real_pairs_from_json(real_pairs_json)

    # Supplement with pairs mined from beam search traces if available
    for trace_dir in trace_dirs:
        batch = mine_dpo_examples_from_traces(trace_dir, rng, max_examples)
        real.extend(batch)
        print(f"[data] {trace_dir}: {len(batch)} pairs (running total: {len(real)})")

    rng.shuffle(real)
    real = real[:max_examples]

    # Fill remaining quota with synthetic examples if real pairs are insufficient
    n_synth = max(0, max_examples - len(real))
    synth   = build_synthetic_dpo_examples(data_path, split, n_synth, rng) \
              if n_synth > 0 else []

    examples = real + synth
    rng.shuffle(examples)
    print(
        f"[data] total DPO examples: {len(examples)}"
        f"  (real={len(real)}, synthetic={len(synth)})"
    )
    return examples


class DPODataset(Dataset):
    """
    Returns paired chosen/rejected token sequences for each DPO example.
    Prompt tokens are masked with -100 in labels so the loss only supervises
    the tactic continuation, not the input context.
    """

    def __init__(
        self,
        examples:      List[DPOExample],
        tokenizer,
        max_prompt_len: int = 640,
        max_tactic_len: int = 64,
    ):
        self.examples       = examples
        self.tokenizer      = tokenizer
        self.max_prompt_len = max_prompt_len
        self.max_tactic_len = max_tactic_len

    def __len__(self) -> int:
        return len(self.examples)

    def _encode(self, prompt: str, tactic: str) -> Tuple[List[int], List[int]]:
        prompt_ids = self.tokenizer(
            prompt,
            max_length=self.max_prompt_len,
            truncation=True,
            add_special_tokens=True,
        )["input_ids"]

        tactic_ids = self.tokenizer(
            tactic + self.tokenizer.eos_token,
            max_length=self.max_tactic_len,
            truncation=True,
            add_special_tokens=False,
        )["input_ids"]

        input_ids = prompt_ids + tactic_ids
        labels    = [-100] * len(prompt_ids) + tactic_ids
        return input_ids, labels

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ex = self.examples[idx]
        ch_ids, ch_labels   = self._encode(ex.prompt, ex.chosen)
        rej_ids, rej_labels = self._encode(ex.prompt, ex.rejected)
        return {
            "chosen_ids":     torch.tensor(ch_ids,    dtype=torch.long),
            "chosen_labels":  torch.tensor(ch_labels, dtype=torch.long),
            "rejected_ids":   torch.tensor(rej_ids,   dtype=torch.long),
            "rejected_labels":torch.tensor(rej_labels,dtype=torch.long),
        }


def _dpo_collate(batch: List[Dict], pad_id: int) -> Dict[str, torch.Tensor]:
    def pad_batch(id_key: str, lab_key: str):
        seqs   = [b[id_key]  for b in batch]
        labels = [b[lab_key] for b in batch]
        max_len = max(s.size(0) for s in seqs)
        bs = len(seqs)
        ids_out  = torch.full((bs, max_len), pad_id, dtype=torch.long)
        labs_out = torch.full((bs, max_len), -100,   dtype=torch.long)
        mask_out = torch.zeros((bs, max_len),         dtype=torch.long)
        for i, (s, l) in enumerate(zip(seqs, labels)):
            n = s.size(0)
            ids_out[i,  :n] = s
            labs_out[i, :n] = l
            mask_out[i, :n] = 1
        return ids_out, labs_out, mask_out

    c_ids, c_labs, c_mask = pad_batch("chosen_ids",   "chosen_labels")
    r_ids, r_labs, r_mask = pad_batch("rejected_ids", "rejected_labels")
    return {
        "chosen_ids":      c_ids,
        "chosen_labels":   c_labs,
        "chosen_mask":     c_mask,
        "rejected_ids":    r_ids,
        "rejected_labels": r_labs,
        "rejected_mask":   r_mask,
    }


def _detect_lora_targets(model) -> List[str]:
    all_names = {
        name.split(".")[-1]
        for name, m in model.named_modules()
        if isinstance(m, nn.Linear)
    }
    for candidate in [{"wqkv", "wo"}, {"q_proj", "k_proj", "v_proj", "o_proj"}]:
        if candidate.issubset(all_names):
            targets = sorted(candidate)
            print(f"[lora] target modules: {targets}")
            return targets
    targets = sorted(all_names)
    print(f"[lora] fallback – all linear layers ({len(targets)} types)")
    return targets


def _sequence_log_prob(
    model,
    input_ids:   torch.Tensor,
    labels:      torch.Tensor,
    attn_mask:   torch.Tensor,
) -> torch.Tensor:
    """Computes the sum of log-probabilities over non-masked label tokens. Returns shape [batch]."""
    outputs  = model(
        input_ids=input_ids,
        attention_mask=attn_mask,
        return_dict=True,
    )
    logits   = outputs.logits                     # [B, T, V]
    # Shift: predict token t+1 from position t
    logits   = logits[:, :-1, :]                  # [B, T-1, V]
    labels   = labels[:, 1:]                      # [B, T-1]
    log_prob = F.log_softmax(logits, dim=-1)      # [B, T-1, V]

    # Gather log-prob of the actual label tokens
    valid_mask = (labels != -100)
    safe_labels = labels.clone()
    safe_labels[~valid_mask] = 0
    token_lp = log_prob.gather(2, safe_labels.unsqueeze(-1)).squeeze(-1)  # [B, T-1]
    token_lp = token_lp * valid_mask.float()
    return token_lp.sum(dim=-1)                   # [B]


def dpo_loss(
    model,
    ref_model,
    batch: Dict[str, torch.Tensor],
    beta:  float,
    device: torch.device,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Computes the DPO loss, training the policy to prefer the chosen (corrected)
    tactic over the rejected (failed) tactic relative to the frozen reference model.
    Beta controls how far the policy is allowed to deviate from the reference.
    """
    c_ids  = batch["chosen_ids"].to(device)
    c_labs = batch["chosen_labels"].to(device)
    c_mask = batch["chosen_mask"].to(device)
    r_ids  = batch["rejected_ids"].to(device)
    r_labs = batch["rejected_labels"].to(device)
    r_mask = batch["rejected_mask"].to(device)

    # Policy log-probs
    pi_chosen   = _sequence_log_prob(model, c_ids, c_labs, c_mask)
    pi_rejected = _sequence_log_prob(model, r_ids, r_labs, r_mask)

    # Reference log-probs (no grad)
    with torch.no_grad():
        ref_chosen   = _sequence_log_prob(ref_model, c_ids, c_labs, c_mask)
        ref_rejected = _sequence_log_prob(ref_model, r_ids, r_labs, r_mask)

    # DPO objective
    logits_chosen   = pi_chosen   - ref_chosen
    logits_rejected = pi_rejected - ref_rejected
    margin = beta * (logits_chosen - logits_rejected)
    loss   = -F.logsigmoid(margin).mean()

    # Diagnostics
    reward_chosen   = (beta * (pi_chosen   - ref_chosen)).mean().item()
    reward_rejected = (beta * (pi_rejected - ref_rejected)).mean().item()
    reward_margin   = reward_chosen - reward_rejected
    chosen_better   = (margin > 0).float().mean().item()

    return loss, {
        "reward_chosen":   reward_chosen,
        "reward_rejected": reward_rejected,
        "reward_margin":   reward_margin,
        "chosen_better":   chosen_better,
    }


def run_epoch(
    model,
    ref_model,
    dataloader:  DataLoader,
    optimizer,
    scheduler,
    beta:        float,
    grad_clip:   float,
    grad_accum:  int,
    device:      torch.device,
    epoch:       int,
    log_every:   int = 50,
) -> Dict[str, float]:
    """Runs one training epoch, accumulating gradients and logging DPO diagnostics."""

    model.train()
    ref_model.eval()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    sum_loss = sum_margin = sum_better = 0.0
    n_steps  = 0
    optimizer.zero_grad()

    for step, batch in enumerate(dataloader):
        loss, diag = dpo_loss(model, ref_model, batch, beta, device)

        (loss / grad_accum).backward()

        sum_loss   += loss.item()
        sum_margin += diag["reward_margin"]
        sum_better += diag["chosen_better"]
        n_steps    += 1

        if (step + 1) % grad_accum == 0:
            trainable = [p for p in model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if (step + 1) % log_every == 0:
            avg = max(n_steps, 1)
            print(
                f"  epoch={epoch}  step={step+1}/{len(dataloader)}"
                f"  loss={sum_loss/avg:.4f}"
                f"  margin={sum_margin/avg:.4f}"
                f"  chosen_better={sum_better/avg:.3f}"
                f"  lr={scheduler.get_last_lr()[0]:.2e}"
            )

    # Flush remaining
    if len(dataloader) % grad_accum != 0:
        trainable = [p for p in model.parameters() if p.requires_grad]
        torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        optimizer.step()
        optimizer.zero_grad()

    avg = max(n_steps, 1)
    return {
        "loss":          sum_loss   / avg,
        "reward_margin": sum_margin / avg,
        "chosen_better": sum_better / avg,
    }


def save_checkpoint(out_dir: str, tag: str, model, tokenizer) -> None:
    ckpt = os.path.join(out_dir, tag)
    os.makedirs(ckpt, exist_ok=True)
    if PEFT_AVAILABLE:
        model.save_pretrained(ckpt)
        tokenizer.save_pretrained(ckpt)
        print(f"[save] LoRA adapter → {ckpt}")
    else:
        torch.save(model.state_dict(), os.path.join(ckpt, "model.pt"))
        print(f"[save] model weights → {ckpt}")


def main() -> None:
    """
    Entry point: loads DPO examples, initialises the policy and frozen reference
    models, runs training, and saves per-epoch and final LoRA checkpoints.
    """
    ap = argparse.ArgumentParser(
        description="Phase II-B: DPO fine-tuning of Error-Conditioned Refiner"
    )
    ap.add_argument("--data-path",    required=True)
    ap.add_argument("--split",        default="train")
    ap.add_argument("--trace-dirs",   default=[], nargs="*",
                    help="model_04 trace directories (optional)")
    ap.add_argument("--real-pairs-json", default="",
                    help="JSON file from collect_dpo_pairs.py with real DPO pairs")
    ap.add_argument("--max-examples", type=int, default=10_000)
    ap.add_argument("--model-id",     default="internlm/internlm2_5-step-prover")
    ap.add_argument("--use-lora",     action="store_true", default=True)
    ap.add_argument("--lora-rank",    type=int, default=8)
    ap.add_argument("--lora-alpha",   type=int, default=16)
    ap.add_argument("--beta",         type=float, default=0.1,
                    help="DPO temperature β (default 0.1)")
    ap.add_argument("--epochs",       type=int,   default=3)
    ap.add_argument("--batch-size",   type=int,   default=1)
    ap.add_argument("--grad-accum",   type=int,   default=16)
    ap.add_argument("--lr",           type=float, default=5e-5)
    ap.add_argument("--grad-clip",    type=float, default=1.0)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-prompt-len", type=int, default=640)
    ap.add_argument("--max-tactic-len", type=int, default=64)
    ap.add_argument("--seed",         type=int,   default=42)
    ap.add_argument("--out-dir",      default="checkpoints/internlm_propB")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    ts = lambda: time.strftime("%Y-%m-%d %H:%M:%S")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{ts()}] device={device}  model={args.model_id}")
    print(f"[{ts()}] β={args.beta}  trace_dirs={args.trace_dirs}")

    examples = load_dpo_examples(
        args.data_path, args.split,
        args.trace_dirs, args.max_examples, args.seed,
        real_pairs_json=args.real_pairs_json,
    )
    if not examples:
        raise RuntimeError(
            "No DPO examples found. Check --trace-dir points to model_04 traces."
        )

    print(f"[{ts()}] loading {args.model_id} …")
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    base  = AutoModelForCausalLM.from_pretrained(
        args.model_id, torch_dtype=dtype,
        device_map="auto", trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_id, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # DPO requires a frozen reference model. Since LoRA delta is zero at init,
    # the reference effectively uses the unmodified base weights throughout training.
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model_id, torch_dtype=dtype,
        device_map="auto", trust_remote_code=True,
    )
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()
    print(f"[{ts()}] reference model loaded and frozen")

    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.use_lora and PEFT_AVAILABLE:
        targets  = _detect_lora_targets(base)
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=targets,
        )
        base = get_peft_model(base, lora_cfg)
        base.print_trainable_parameters()
    elif args.use_lora:
        print("[WARN] peft not available – training base model (may OOM)")
    else:
        for p in base.parameters():
            p.requires_grad_(False)
        print("[model] frozen backbone – DPO with no parameter updates")

    dataset = DPODataset(
        examples, tokenizer,
        max_prompt_len=args.max_prompt_len,
        max_tactic_len=args.max_tactic_len,
    )
    pad_id  = tokenizer.pad_token_id or tokenizer.eos_token_id
    loader  = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=0,
        collate_fn=lambda b: _dpo_collate(b, pad_id),
    )
    print(f"[data] dataset={len(dataset)}  batches/epoch={len(loader)}")

    trainable    = [p for p in base.parameters() if p.requires_grad]
    optimizer    = AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total_steps  = (len(loader) // args.grad_accum) * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_ratio))
    scheduler    = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
    print(f"[opt] total_steps={total_steps}  warmup={warmup_steps}")

    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        print(f"\n[{ts()}] Epoch {epoch}/{args.epochs}")
        metrics = run_epoch(
            base, ref_model, loader,
            optimizer, scheduler,
            beta=args.beta, grad_clip=args.grad_clip,
            grad_accum=args.grad_accum, device=device, epoch=epoch,
        )
        dt = time.time() - t0
        print(
            f"[{ts()}] epoch={epoch}"
            f"  loss={metrics['loss']:.4f}"
            f"  margin={metrics['reward_margin']:.4f}"
            f"  chosen_better={metrics['chosen_better']:.3f}"
            f"  elapsed={dt:.0f}s"
        )
        metrics.update({"epoch": epoch, "elapsed_s": dt})
        history.append(metrics)
        save_checkpoint(args.out_dir, f"epoch_{epoch}", base, tokenizer)

    save_checkpoint(args.out_dir, "final", base, tokenizer)

    with open(os.path.join(args.out_dir, "training_history.json"), "w") as f:
        json.dump({"args": vars(args), "history": history}, f, indent=2)

    print(f"\n[{ts()}] Training complete → {args.out_dir}/final")
    print(f"  Key metric to check: chosen_better (should be > 0.6)")


if __name__ == "__main__":
    main()
