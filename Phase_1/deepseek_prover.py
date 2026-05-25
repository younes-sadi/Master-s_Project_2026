#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Filename   : deepseek_beam_search_prover.py
# Description: Phase I evaluation of DeepSeek-Prover-v1.5-RL on the LeanDojo
#              Benchmark 4 (random test split, 1,000 theorems). Runs beam search
#              over the Lean 4 proof environment and records the step-level
#              error probability metrics defined in the thesis.

#               Section 2.5 — Error Probability Framework;
#               Section 3.4 — DeepSeek-Prover-v1.5-RL results]
#
# Dependencies: torch, transformers, lean_dojo, numpy

import os
import re
import json
import time
import argparse
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from lean_dojo import Dojo, Theorem, LeanGitRepo
from lean_dojo import TacticState, LeanError, ProofFinished

def set_seeds(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def now_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

def safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def sanitize_tag(text: str) -> str:
    text = text.replace("/", "_").replace(":", "_")
    text = re.sub(r"[^a-zA-Z0-9_.-]+", "_", text)
    return text[:160]

def read_split(data_path: str, split: str) -> List[Dict[str, Any]]:
    if split == "valid":
        split = "val"
    file_path = os.path.join(data_path, f"{split}.json")
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise TypeError(f"Expected list in {file_path}, got {type(data)}")
    return data

def uniq_keep_order(items: List[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out

def short_state_pp(pp: str, limit: int = 5000) -> str:
    pp = (pp or "").strip()
    if len(pp) <= limit:
        return pp
    return pp[:limit] + "\n[TRUNCATED]\n"

def get_state_pp(state: Any) -> str:
    pp = getattr(state, "pp", "")
    if not isinstance(pp, str):
        pp = str(pp)
    return pp

def get_num_goals(state: Any) -> int:
    num_goals = getattr(state, "num_goals", None)
    if isinstance(num_goals, int):
        return num_goals
    pp = get_state_pp(state)
    return max(1, pp.count("⊢"))

def is_tactic_state(x: Any) -> bool:
    return isinstance(x, TacticState)

def is_lean_error(x: Any) -> bool:
    return isinstance(x, LeanError)

def is_proof_finished(x: Any) -> bool:
    return isinstance(x, ProofFinished)

def build_prompt(state_pp: str, prev_tactics: List[str]) -> str:
    prev = "\n".join(prev_tactics) if prev_tactics else "None"
    return (
        "STATE:\n"
        f"{state_pp}\n\n"
        "PREVIOUS_TACTICS:\n"
        f"{prev}\n\n"
        "NEXT_TACTIC:\n"
    )

_CODEFENCE_RE = re.compile(r"```(?:lean|lean4)?\s*([\s\S]*?)```", re.IGNORECASE)

def _balanced_pairs_ok(text: str) -> bool:
    pairs = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
    closes = {v: k for k, v in pairs.items()}
    stack = []
    for ch in text:
        if ch in pairs:
            stack.append(ch)
        elif ch in closes:
            if not stack or stack[-1] != closes[ch]:
                return False
            stack.pop()
    return len(stack) == 0

def _is_obviously_incomplete(tactic: str) -> bool:
    t = tactic.strip()
    if t.endswith(("[", "{", "(", "⟨")):
        return True
    if (t.startswith("rw [") or "rw [" in t) and "]" not in t:
        return True
    if (t.startswith("simp [") or "simp [" in t) and "]" not in t:
        return True
    if t.endswith(("=>", ":=", ":")):
        return True
    return False

def clean_generated_tactic(gen_text: str) -> str:
    """
    Strips code fences, explanation text, and malformed output from a raw
    model generation before submitting it to the Lean 4 kernel.
    """
    text = (gen_text or "").strip()

    match = _CODEFENCE_RE.search(text)
    if match:
        text = match.group(1).strip()

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""

    tactic = lines[0]
    tactic = tactic.split("```")[0].strip()
    tactic = tactic.split("Explanation:")[0].strip()
    tactic = tactic.split("---")[0].strip()
    tactic = tactic.strip("`").strip().strip('"').strip("'").strip()

    if tactic.lower() in {"lean", "lean4", "tactic", "sorry"}:
        return ""
    if _is_obviously_incomplete(tactic):
        return ""
    if not _balanced_pairs_ok(tactic):
        return ""
    if len(tactic) > 240:
        return ""

    return tactic

def rank_tactics(tactics: List[str], step_idx: int) -> List[str]:
    # Heuristic ordering: promote tactics with high Mathlib success rates;
    # demote plain 'simp' which is slow and rarely closes early goals.
    good_prefixes = [
        "intro", "intros", "simp?", "aesop", "aesop?",
        "ext", "constructor", "cases", "rcases",
        "refine", "apply", "exact", "rfl",
        "have", "rw ", "rw [", "simp ", "simp [",
        "linarith", "nlinarith", "ring", "omega",
    ]

    def key(tactic: str) -> Tuple[int, int]:
        tt = tactic.strip()
        if tt == "simp":
            return (10, 999)
        if step_idx <= 1 and tt.startswith("simp"):
            return (6, 0)
        for idx, prefix in enumerate(good_prefixes):
            if tt.startswith(prefix):
                return (0, idx)
        return (3, 500)

    return sorted(tactics, key=key)

def dojo_apply_tactic(dojo: Any, state: Any, tactic: str) -> Any:
    if hasattr(dojo, "run_tactic"):
        return dojo.run_tactic(state, tactic)
    if hasattr(dojo, "run_tac"):
        return dojo.run_tac(state, tactic)
    if hasattr(dojo, "run"):
        return dojo.run(state, tactic)
    raise AttributeError("Dojo has no known runner (run_tactic/run_tac/run).")

def progressed(prev: TacticState, new: TacticState) -> bool:
    prev_goals = get_num_goals(prev)
    new_goals = get_num_goals(new)
    if new_goals < prev_goals:
        return True
    return get_state_pp(new).strip() != get_state_pp(prev).strip()

def state_score(prev_state: Any, new_state: Any, steps: int) -> float:
    """
    Heuristic score used to rank beam nodes at each search step.
    Rewards goal reduction, penalises remaining goals, state verbosity,
    and proof length.
    """
    prev_goals = get_num_goals(prev_state)
    new_goals = get_num_goals(new_state)
    prev_pp = get_state_pp(prev_state).strip()
    new_pp = get_state_pp(new_state).strip()

    goal_delta = prev_goals - new_goals
    changed = 1.0 if new_pp != prev_pp else 0.0

    return (
        20.0 * goal_delta
        + 2.0 * changed
        - 2.0 * new_goals
        - 0.0003 * len(new_pp)
        - 0.05 * steps
    )

def classify_lean_error(msg: str) -> str:
    """
    Separates syntactic parse failures from semantic (type-checking) failures.
    This distinction drives the Rsyn / Rlog split in the error probability
    framework.
    """
    lower = (msg or "").lower()
    syntax_markers = [
        "parse error",
        "parser error",
        "parsing error",
        "unexpected token",
        "expected",
        "missing",
        "unterminated",
        "invalid syntax",
    ]
    for marker in syntax_markers:
        if marker in lower:
            return "syntax"
    return "semantic"

@dataclass
class BeamNode:
    score: float
    state: Any
    proof: List[str]
    steps: int

class DeepSeekModel:
    """
    Wraps DeepSeek-Prover-v1.5-RL for tactic generation via nucleus sampling.
    """

    def __init__(self, model_id: str, max_new_tokens: int, device: str):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.device = device

        print(f"[{now_ts()}] Loading tokenizer: {model_id}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # float16 halves VRAM consumption, keeping within the 32 GB V100 limit
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"[{now_ts()}] Loading model: {model_id}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
        )
        self.model.eval()

    @torch.no_grad()
    def propose_tactics(self, prompt: str, n_candidates: int, temperature: float, top_p: float) -> List[str]:
        """
        Generates n_candidates tactics using nucleus sampling (τ = 0.7, top-p = 0.95).
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_len = inputs["input_ids"].shape[1]

        do_sample = temperature > 0.0
        gen_kwargs = {
            **inputs,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "num_return_sequences": n_candidates,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "return_dict_in_generate": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = max(temperature, 1e-6)
            gen_kwargs["top_p"] = top_p

        out = self.model.generate(**gen_kwargs)

        generated = []
        for seq in out.sequences:
            new_tokens = seq[input_len:]
            generated.append(self.tokenizer.decode(new_tokens, skip_special_tokens=True))
        return generated

# Structurally safe tactics injected at step 0 to seed the search
SAFE_BOOTSTRAP_TACTICS = [
    "intro",
    "intros",
    "simp?",
    "aesop?",
    "aesop",
    "ext",
    "constructor",
    "cases h",
    "cases h_1",
]

def run_beam_search(
    dojo: Any,
    init_state: Any,
    model: DeepSeekModel,
    timeout_s: int,
    max_steps: int,
    n_candidates: int,
    beam_size: int,
    max_nodes: int,
    temperature: float,
    top_p: float,
    trace: Dict[str, Any],
) -> Tuple[bool, List[str], str, Dict[str, Any]]:
    """
    Beam search over the Lean 4 proof state space.

    At each step, n_candidates tactics are proposed per beam node, submitted
    to the Lean 4 kernel, and classified. The beam_size highest-scoring
    successors are kept for the next step. Tactic outcomes populate the
    Ngen / Nsyn / Nvalid counters used to compute P(Error).
    """
    start_time = time.time()
    expanded_nodes = 0

    # Step-level counters for Rsyn, Rlog, P(Error)
    counts = {
        "Ngen": 0,
        "Nsyn": 0,
        "Nvalid": 0,
        "error_syn": 0,
        "error_sem": 0,
        "error_exception": 0,
        "invalid_model_output": 0,
        "no_progress": 0,
        "unknown_result_type": 0,
        "proof_finished": 0,
    }

    root = BeamNode(score=0.0, state=init_state, proof=[], steps=0)
    beams: List[BeamNode] = [root]

    trace["steps"] = []
    trace["search"] = {
        "timeout_s": timeout_s,
        "max_steps": max_steps,
        "n_candidates": n_candidates,
        "beam_size": beam_size,
        "max_nodes": max_nodes,
        "temperature": temperature,
        "top_p": top_p,
    }

    for step_idx in range(max_steps):
        if time.time() - start_time > timeout_s:
            trace["final"] = {"status": "timeout", "expanded_nodes": expanded_nodes}
            return False, [], "timeout", counts

        new_nodes: List[BeamNode] = []
        step_trace = {"step": step_idx, "beams_in": len(beams), "expanded": []}

        for b_idx, node in enumerate(beams):
            if time.time() - start_time > timeout_s:
                break
            if expanded_nodes >= max_nodes:
                break

            state_pp = short_state_pp(get_state_pp(node.state))
            prompt = build_prompt(state_pp, node.proof)

            candidates: List[str] = []
            if step_idx == 0 and not node.proof:
                candidates.extend(SAFE_BOOTSTRAP_TACTICS)

            raw = model.propose_tactics(prompt, n_candidates, temperature, top_p)
            cleaned = []
            for txt in raw:
                tactic = clean_generated_tactic(txt)
                if tactic:
                    cleaned.append(tactic)
                else:
                    counts["invalid_model_output"] += 1

            cleaned = uniq_keep_order(cleaned)
            cleaned = rank_tactics(cleaned, step_idx)

            candidates.extend(cleaned)
            candidates = uniq_keep_order(candidates)
            candidates = candidates[:n_candidates]

            beam_info = {
                "beam_index": b_idx,
                "num_prev_tactics": len(node.proof),
                "state_num_goals": get_num_goals(node.state),
                "tried": [],
            }

            for tactic in candidates:
                if time.time() - start_time > timeout_s:
                    break
                if expanded_nodes >= max_nodes:
                    break

                expanded_nodes += 1
                counts["Ngen"] += 1
                t0 = time.time()

                try:
                    res = dojo_apply_tactic(dojo, node.state, tactic)
                except Exception as e:
                    counts["error_exception"] += 1
                    beam_info["tried"].append({
                        "tactic": tactic,
                        "ok": False,
                        "kind": "exception",
                        "error": repr(e),
                        "dt": time.time() - t0,
                    })
                    continue

                dt = time.time() - t0

                if is_proof_finished(res):
                    counts["Nsyn"] += 1
                    counts["Nvalid"] += 1
                    counts["proof_finished"] += 1
                    beam_info["tried"].append({
                        "tactic": tactic,
                        "ok": True,
                        "kind": "ProofFinished",
                        "dt": dt,
                    })
                    step_trace["expanded"].append(beam_info)
                    trace["steps"].append(step_trace)
                    trace["final"] = {
                        "status": "proved",
                        "expanded_nodes": expanded_nodes,
                        "proof": node.proof + [tactic],
                    }
                    return True, node.proof + [tactic], "proved", counts

                if is_lean_error(res):
                    msg = getattr(res, "msg", None) or str(res)
                    err_type = classify_lean_error(msg)
                    if err_type == "syntax":
                        counts["error_syn"] += 1
                    else:
                        # Syntactically valid but logically wrong: semantic hallucination
                        counts["Nsyn"] += 1
                        counts["error_sem"] += 1
                    beam_info["tried"].append({
                        "tactic": tactic,
                        "ok": False,
                        "kind": "LeanError",
                        "error_type": err_type,
                        "error": msg,
                        "dt": dt,
                    })
                    continue

                if is_tactic_state(res):
                    counts["Nsyn"] += 1
                    if not progressed(node.state, res):
                        # Tactic accepted but state unchanged — counted as semantic failure
                        counts["error_sem"] += 1
                        counts["no_progress"] += 1
                        beam_info["tried"].append({
                            "tactic": tactic,
                            "ok": False,
                            "kind": "no_progress",
                            "error_type": "semantic",
                            "dt": dt,
                        })
                        continue

                    counts["Nvalid"] += 1
                    score = state_score(node.state, res, node.steps + 1)
                    new_nodes.append(
                        BeamNode(
                            score=score,
                            state=res,
                            proof=node.proof + [tactic],
                            steps=node.steps + 1,
                        )
                    )
                    beam_info["tried"].append({
                        "tactic": tactic,
                        "ok": True,
                        "kind": "TacticState",
                        "new_score": score,
                        "new_num_goals": get_num_goals(res),
                        "dt": dt,
                    })
                    continue

                counts["unknown_result_type"] += 1
                beam_info["tried"].append({
                    "tactic": tactic,
                    "ok": False,
                    "kind": "unknown_result_type",
                    "result_type": str(type(res)),
                    "dt": dt,
                })

            step_trace["expanded"].append(beam_info)

        trace["steps"].append(step_trace)

        if expanded_nodes >= max_nodes:
            trace["final"] = {"status": "max_nodes", "expanded_nodes": expanded_nodes}
            return False, [], "max_nodes", counts

        if not new_nodes:
            trace["final"] = {"status": "no_more_states", "expanded_nodes": expanded_nodes}
            return False, [], "no_more_states", counts

        # Keep the top-K nodes by score for the next step
        new_nodes.sort(key=lambda node: node.score, reverse=True)
        beams = new_nodes[:beam_size]

    trace["final"] = {"status": "max_steps", "expanded_nodes": expanded_nodes}
    return False, [], "max_steps", counts

@dataclass
class Result:
    index: int
    full_name: str
    file_path: str
    proved: bool
    status: str
    elapsed_s: float
    proof: List[str]
    trace_path: str
    error: Optional[str]
    expanded_nodes: int
    metrics: Dict[str, Any]

def theorem_id(entry: Dict[str, Any]) -> str:
    return sanitize_tag(f"{entry.get('full_name', '')}_{entry.get('file_path', '')}")

def entry_to_theorem(entry: Dict[str, Any]) -> Theorem:
    repo = LeanGitRepo(entry["url"], entry["commit"])
    return Theorem(repo, Path(entry["file_path"]), entry["full_name"])

def finalize_metrics(counts: Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes Rsyn, Rlog, and P(Error) from accumulated tactic counts.
    """
    ngen = counts["Ngen"]
    nsyn = counts["Nsyn"]
    nvalid = counts["Nvalid"]
    rsyn = nsyn / ngen if ngen > 0 else 0.0
    rlog = nvalid / nsyn if nsyn > 0 else 0.0
    perror = 1.0 - rlog if nsyn > 0 else 1.0
    return {
        **counts,
        "R_syn": rsyn,
        "R_log": rlog,
        "P_error": perror,
    }

def main() -> None:
    """
    Entry point: parses arguments, runs beam search evaluation over the
    specified theorem set, and writes per-theorem traces and a summary JSON.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--split", required=True, choices=["train", "val", "valid", "test"])
    parser.add_argument("--num-theorems", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--max-steps", type=int, default=24)
    parser.add_argument("--n-candidates", type=int, default=48)
    parser.add_argument("--beam-size", type=int, default=16)
    parser.add_argument("--max-nodes", type=int, default=8000)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    set_seeds(args.seed)
    safe_mkdir("logs")
    safe_mkdir("outputs")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{now_ts()}] device={device}")
    print(f"[{now_ts()}] model={args.model_id}")
    print(f"[{now_ts()}] data={args.data_path} split={args.split} n={args.num_theorems}")

    model_tag = sanitize_tag(args.model_id)
    trace_dir = os.path.join("outputs", f"traces_{model_tag}")
    safe_mkdir(trace_dir)

    entries = read_split(args.data_path, args.split)
    if args.num_theorems and args.num_theorems > 0:
        entries = entries[:args.num_theorems]

    model = DeepSeekModel(args.model_id, args.max_new_tokens, device)

    results: List[Result] = []
    solved = 0
    status_counts: Dict[str, int] = {}
    totals = {
        "Ngen": 0,
        "Nsyn": 0,
        "Nvalid": 0,
        "error_syn": 0,
        "error_sem": 0,
        "error_exception": 0,
        "invalid_model_output": 0,
        "no_progress": 0,
        "unknown_result_type": 0,
        "proof_finished": 0,
        "expanded_nodes": 0,
        "elapsed_s": 0.0,
    }

    for idx, entry in enumerate(entries):
        t0 = time.time()
        theorem_name = entry.get("full_name", "")
        file_path = entry.get("file_path", "")
        print(f"\n[{now_ts()}] ({idx + 1}/{len(entries)}) Theorem: {theorem_name}")
        print(f" file: {file_path}")

        trace: Dict[str, Any] = {
            "index": idx,
            "theorem": {
                "full_name": theorem_name,
                "file_path": file_path,
                "url": entry.get("url", ""),
                "commit": entry.get("commit", ""),
            },
            "start_time": now_ts(),
            "model": {"model_id": args.model_id},
        }

        proved = False
        proof: List[str] = []
        status = "error"
        error_msg: Optional[str] = None
        counts = {
            "Ngen": 0,
            "Nsyn": 0,
            "Nvalid": 0,
            "error_syn": 0,
            "error_sem": 0,
            "error_exception": 0,
            "invalid_model_output": 0,
            "no_progress": 0,
            "unknown_result_type": 0,
            "proof_finished": 0,
        }
        expanded_nodes = 0

        try:
            theorem = entry_to_theorem(entry)
            with Dojo(theorem, timeout=args.timeout) as (dojo, init_state):
                if is_proof_finished(init_state):
                    proved, proof, status = True, [], "proved"
                    counts["Nsyn"] = 1
                    counts["Nvalid"] = 1
                    counts["proof_finished"] = 1
                    trace["final"] = {"status": "proved", "proof": []}
                elif is_lean_error(init_state):
                    msg = getattr(init_state, "msg", None) or str(init_state)
                    error_msg = msg
                    status = "error_init"
                    err_type = classify_lean_error(msg)
                    if err_type == "syntax":
                        counts["error_syn"] += 1
                    else:
                        counts["Nsyn"] += 1
                        counts["error_sem"] += 1
                    trace["final"] = {"status": "error_init", "error": msg, "error_type": err_type}
                else:
                    proved, proof, status, counts = run_beam_search(
                        dojo=dojo,
                        init_state=init_state,
                        model=model,
                        timeout_s=args.timeout,
                        max_steps=args.max_steps,
                        n_candidates=args.n_candidates,
                        beam_size=args.beam_size,
                        max_nodes=args.max_nodes,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        trace=trace,
                    )
        except Exception as e:
            error_msg = repr(e)
            status = "exception"
            counts["error_exception"] += 1
            trace["final"] = {"status": "exception", "error": error_msg}

        dt = time.time() - t0
        trace["end_time"] = now_ts()
        trace["elapsed_s"] = dt
        expanded_nodes = int(trace.get("final", {}).get("expanded_nodes", 0))

        metrics = finalize_metrics(counts)
        trace["metrics"] = metrics

        trace_name = theorem_id(entry) or f"theorem_{idx}"
        trace_path = os.path.join(trace_dir, f"{trace_name}.json")
        with open(trace_path, "w", encoding="utf-8") as f:
            json.dump(trace, f, ensure_ascii=False, indent=2)

        solved += int(proved)
        status_counts[status] = status_counts.get(status, 0) + 1
        totals["elapsed_s"] += dt
        totals["expanded_nodes"] += expanded_nodes
        for key in [
            "Ngen", "Nsyn", "Nvalid", "error_syn", "error_sem",
            "error_exception", "invalid_model_output", "no_progress",
            "unknown_result_type", "proof_finished",
        ]:
            totals[key] += metrics[key]

        results.append(Result(
            index=idx,
            full_name=theorem_name,
            file_path=file_path,
            proved=proved,
            status=status,
            elapsed_s=dt,
            proof=proof,
            trace_path=trace_path,
            error=error_msg,
            expanded_nodes=expanded_nodes,
            metrics=metrics,
        ))

        print(
            f"[{now_ts()}] -> status={status} proved={proved} time={dt:.1f}s "
            f"(solved so far {solved}/{idx + 1})"
        )

    total = len(results)
    pass_rate = solved / total if total else 0.0

    # Aggregate global Rsyn, Rlog, P(Error) across all 1,000 theorems
    global_metrics = finalize_metrics({
        "Ngen": totals["Ngen"],
        "Nsyn": totals["Nsyn"],
        "Nvalid": totals["Nvalid"],
        "error_syn": totals["error_syn"],
        "error_sem": totals["error_sem"],
        "error_exception": totals["error_exception"],
        "invalid_model_output": totals["invalid_model_output"],
        "no_progress": totals["no_progress"],
        "unknown_result_type": totals["unknown_result_type"],
        "proof_finished": totals["proof_finished"],
    })

    out_obj = {
        "meta": {
            "model_id": args.model_id,
            "split": args.split,
            "data_path": args.data_path,
            "num_theorems": total,
            "timestamp": now_ts(),
            "args": vars(args),
            "trace_dir": trace_dir,
        },
        "summary": {
            "solved": solved,
            "total": total,
            "pass_rate": pass_rate,
            "avg_time_s": totals["elapsed_s"] / total if total else 0.0,
            "avg_expanded_nodes": totals["expanded_nodes"] / total if total else 0.0,
            "status_counts": status_counts,
            "metrics": global_metrics,
        },
        "results": [asdict(result) for result in results],
    }

    safe_mkdir(os.path.dirname(args.out) or ".")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    print(f"\n[{now_ts()}] DONE")
    print(f" Output: {args.out}")
    print(f" PASS RATE: {solved}/{total} = {pass_rate:.2%}")
    print(f" Traces: {trace_dir}")

if __name__ == "__main__":
    main()
