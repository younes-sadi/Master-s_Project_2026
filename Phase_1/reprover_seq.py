#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Filename   : reprover_sequential_dojo_evaluator.py
# Description: Sequential Dojo-based evaluation of the ReProver ByT5 tactic generator,
#              capturing step-level metrics (Rsyn, Rlog, P(Error)) that the parallel
#              DistributedProver does not expose.
#
# Dependencies: torch, transformers, lean_dojo, loguru

import os
import re
import json
import uuid
import time
import heapq
import hashlib
import argparse
from typing import List, Dict, Any, Tuple, Optional
from statistics import mean
from dataclasses import dataclass, field
from collections import Counter
import math

import torch
from loguru import logger
from lean_dojo import (
    LeanGitRepo, Theorem, Pos, Dojo,
    is_available_in_cache, TacticState, LeanError, ProofFinished
)

# Uses the same ByT5 generator as the parallel DistributedProver evaluation
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


SYN_PATTERNS = [
    r"expected",
    r"unknown identifier",
    r"unknown tactic",
    r"invalid syntax",
    r"parsing",
    r"unexpected token",
]

def classify_error(msg: str) -> str:
    """Classifies a Lean 4 error as syntactic ('syn') or semantic ('sem').
    Drives the Rsyn / Rlog split in the error probability metrics."""
    if not msg:
        return "sem"
    ml = msg.lower()
    for pat in SYN_PATTERNS:
        if re.search(pat, ml):
            return "syn"
    return "sem"


@dataclass(order=True)
class Node:
    priority:  float
    state:     Any   = field(compare=False)
    proof:     List[str] = field(compare=False)
    depth:     int   = field(compare=False, default=0)


def load_theorems(data_path: str, split: str, num_theorems: int):
    """Loads theorems and sorts them by deterministic MD5 hash, matching
    the ordering used in the parallel DistributedProver evaluation."""
    data_file = os.path.join(data_path, f"{split}.json")
    data = json.load(open(data_file))

    pairs = []
    for t in data:
        repo = LeanGitRepo(t["url"], t["commit"])
        thm  = Theorem(repo, t["file_path"], t["full_name"])
        pos  = Pos(*t["start"])
        pairs.append((thm, pos))

    pairs.sort(key=lambda x: hashlib.md5(
        f"{x[0].file_path}:{x[0].full_name}".encode()).hexdigest())

    if num_theorems:
        pairs = pairs[:num_theorems]

    for repo in {p[0].repo for p in pairs}:
        assert is_available_in_cache(repo), f"Repo not cached: {repo}"

    return pairs


def prove_theorem(
    theorem: Theorem,
    position: Pos,
    generator,
    timeout_s: int,
    max_expansions: int,
    num_tactics: int,
) -> Dict[str, Any]:
    """
    Best-first proof search through Dojo, logging every tactic attempt.
    Returns a metrics dict with Ngen, Nsyn, Nvalid, proof, and status.
    """
    Ngen = 0
    Nsyn = 0
    Nvalid = 0
    error_syn = 0
    error_sem = 0

    status  = "failed"
    proof   = []
    elapsed = 0.0

    t0 = time.time()

    try:
        with Dojo(theorem, timeout=timeout_s) as (dojo, init_state):
            if not isinstance(init_state, TacticState):
                status = "init_error"
                elapsed = time.time() - t0
                return _make_result(status, proof, elapsed,
                                    Ngen, Nsyn, Nvalid, error_syn, error_sem)

            # Min-heap ordered by (-score, depth) for best-first expansion
            heap: List[Node] = []
            heapq.heappush(heap, Node(priority=0.0, state=init_state,
                                      proof=[], depth=0))
            # Track visited proof states to avoid re-expanding duplicate states
            visited = set()
            expansions = 0

            while heap and (time.time() - t0) < timeout_s:
                node = heapq.heappop(heap)

                state_pp = getattr(node.state, "pp", "")
                if state_pp in visited:
                    continue
                visited.add(state_pp)

                if expansions >= max_expansions:
                    status = "max_expansions"
                    break

                expansions += 1

                # Generate tactics from the ByT5 model
                try:
                    tokenizer, model_gen, device = generator
                    inputs = tokenizer(state_pp, return_tensors="pt",
                                       max_length=512, truncation=True).to(device)
                    with torch.no_grad():
                        outputs = model_gen.generate(
                            **inputs,
                            num_beams=num_tactics,
                            num_return_sequences=num_tactics,
                            max_new_tokens=64,
                            early_stopping=True,
                        )
                    tactics_raw = tokenizer.batch_decode(outputs, skip_special_tokens=True)
                    # Score tactics by beam rank: best beam gets highest score
                    suggestions = [(t.strip(), 1.0/(i+1))
                                   for i, t in enumerate(tactics_raw) if t.strip()]
                except Exception as e:
                    logger.warning(f"Generator error: {e}")
                    continue

                if not suggestions:
                    continue

                for tactic, score in suggestions:
                    if (time.time() - t0) >= timeout_s:
                        break

                    tactic = tactic.strip()
                    if not tactic:
                        continue

                    Ngen += 1

                    try:
                        res = dojo.run_tac(node.state, tactic)
                    except Exception as exc:
                        error_sem += 1
                        continue

                    if isinstance(res, LeanError):
                        msg = getattr(res, "error", "") or str(res)
                        if classify_error(msg) == "syn":
                            error_syn += 1
                        else:
                            # Syntactically valid but logically rejected: semantic hallucination
                            Nsyn += 1
                            error_sem += 1
                        continue

                    # Tactic passed syntax checking
                    Nsyn += 1

                    if isinstance(res, ProofFinished):
                        Nvalid += 1
                        status = "proved"
                        proof  = node.proof + [tactic]
                        elapsed = time.time() - t0
                        return _make_result(status, proof, elapsed,
                                            Ngen, Nsyn, Nvalid,
                                            error_syn, error_sem)

                    if isinstance(res, TacticState):
                        new_pp = getattr(res, "pp", "")
                        if new_pp and new_pp not in visited:
                            Nvalid += 1
                            priority = -(score + 0.1 * node.depth)
                            heapq.heappush(heap, Node(
                                priority=priority,
                                state=res,
                                proof=node.proof + [tactic],
                                depth=node.depth + 1,
                            ))

            if status == "failed":
                if not heap:
                    status = "no_more_states"
                elif (time.time() - t0) >= timeout_s:
                    status = "timeout"

    except Exception as exc:
        status = f"exception: {str(exc)[:100]}"

    elapsed = time.time() - t0
    return _make_result(status, proof, elapsed,
                        Ngen, Nsyn, Nvalid, error_syn, error_sem)


def _make_result(status, proof, elapsed, Ngen, Nsyn, Nvalid, esyn, esem):
    """Computes per-theorem Rsyn, Rlog, and P(Error) from tactic counters."""
    R_syn  = Nsyn  / Ngen  if Ngen  > 0 else 0.0
    R_log  = Nvalid / Nsyn if Nsyn  > 0 else 0.0
    return {
        "status":    status,
        "proved":    status == "proved",
        "proof":     proof,
        "elapsed_s": elapsed,
        "Ngen":      Ngen,
        "Nsyn":      Nsyn,
        "Nvalid":    Nvalid,
        "error_syn": esyn,
        "error_sem": esem,
        "R_syn":     R_syn,
        "R_log":     R_log,
        "P_error":   1.0 - R_log,
    }


def main():
    """
    Runs sequential Dojo evaluation, aggregates global error probability metrics,
    and computes the Tactic Diversity Index (TDI) via Shannon entropy over proof tactics.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path",          required=True)
    ap.add_argument("--split",              default="test")
    ap.add_argument("--num-theorems",       type=int, default=100)
    ap.add_argument("--timeout",            type=int, default=180)
    ap.add_argument("--max-expansions",     type=int, default=1500)
    ap.add_argument("--num-sampled-tactics",type=int, default=64)
    ap.add_argument("--gen-ckpt-path",      required=True)
    ap.add_argument("--save-json",          required=True)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Loading generator from {args.gen_ckpt_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.gen_ckpt_path)
    model_gen  = AutoModelForSeq2SeqLM.from_pretrained(args.gen_ckpt_path).to(device)
    model_gen.eval()
    generator = (tokenizer, model_gen, device)
    logger.info("Generator loaded")

    pairs = load_theorems(args.data_path, args.split, args.num_theorems)
    logger.info(f"Loaded {len(pairs)} theorems")

    results    = []
    solved     = 0
    global_gen = global_syn = global_valid = global_esyn = global_esem = 0

    for i, (thm, pos) in enumerate(pairs):
        t0 = time.time()
        res = prove_theorem(
            thm, pos, generator,
            timeout_s=args.timeout,
            max_expansions=args.max_expansions,
            num_tactics=args.num_sampled_tactics,
        )

        if res["proved"]:
            solved += 1

        global_gen   += res["Ngen"]
        global_syn   += res["Nsyn"]
        global_valid += res["Nvalid"]
        global_esyn  += res["error_syn"]
        global_esem  += res["error_sem"]

        results.append({
            "full_name": thm.full_name,
            "file_path": str(thm.file_path),
            **res,
        })

        elapsed = time.time() - t0
        logger.info(
            f"[{i+1}/{len(pairs)}] {thm.full_name[:50]}"
            f"  status={res['status']}  time={res['elapsed_s']:.1f}s"
            f"  (solved {solved}/{i+1})"
        )

    # Global Rsyn, Rlog, P(Error) across all theorems
    R_syn_global  = global_syn   / global_gen  if global_gen  > 0 else 0.0
    R_log_global  = global_valid / global_syn  if global_syn  > 0 else 0.0

    # TDI: Shannon entropy over tactic stems from all proved proofs
    all_tactics = [t for r in results if r["proved"] for t in r["proof"]]
    stems       = [t.split()[0] if t.split() else t for t in all_tactics]
    counts      = Counter(stems)
    total_stems = sum(counts.values())
    entropy     = (-sum((c/total_stems)*math.log2(c/total_stems)
                        for c in counts.values())
                   if total_stems > 0 else 0.0)

    avg_proof_len = (sum(len(r["proof"]) for r in results if r["proved"]) / solved
                     if solved > 0 else 0.0)

    status_counts = Counter(r["status"] for r in results)

    summary = {
        "proved":       solved,
        "failed":       len(results) - solved,
        "total":        len(results),
        "pass_rate":    solved / len(results),
        "avg_time_s":   mean(r["elapsed_s"] for r in results),
        "status_counts": dict(status_counts),
        "step_level_metrics": {
            "supported":    True,
            "Ngen":         global_gen,
            "Nsyn":         global_syn,
            "Nvalid":       global_valid,
            "error_syn":    global_esyn,
            "error_sem":    global_esem,
            "R_syn":        round(R_syn_global, 4),
            "R_log":        round(R_log_global, 4),
            "P_error":      round(1.0 - R_log_global, 4),
        },
        "tdi": {
            "entropy_bits": round(entropy, 4),
            "avg_proof_length": round(avg_proof_len, 2),
            "top_tactics": counts.most_common(10),
        },
    }

    out = {
        "run_id":  str(uuid.uuid4()),
        "summary": summary,
        "config":  vars(args),
        "results": results,
    }

    with open(args.save_json, "w") as f:
        json.dump(out, f, indent=2)

    logger.info("=== DONE ===")
    logger.info(f"Pass@1     : {solved}/{len(results)} = {summary['pass_rate']:.3f}")
    logger.info(f"R_syn      : {R_syn_global:.4f}")
    logger.info(f"R_log      : {R_log_global:.4f}")
    logger.info(f"P(Error)   : {1-R_log_global:.4f}")
    logger.info(f"TDI        : {entropy:.4f} bits")


if __name__ == "__main__":
    main()
