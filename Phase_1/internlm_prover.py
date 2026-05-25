#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Filename   : internlm_beam_search_prover.py
# Description: Phase I evaluation of InternLM2.5-StepProver on the LeanDojo
#              Benchmark 4 (random test split, 1,000 theorems). Runs a
#              state-aware beam search over the Lean 4 proof environment and
#              records step-level error probability metrics.
#
# Dependencies: torch, transformers, lean_dojo

import os
import re
import json
import time
import argparse
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple, Set

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from lean_dojo import Dojo, Theorem, LeanGitRepo
from lean_dojo import TacticState, LeanError, ProofFinished


def now_ts() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def safe_mkdir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def sanitize_tag(s: str) -> str:
    s = s.replace("/", "_").replace(":", "_")
    s = re.sub(r"[^a-zA-Z0-9_.-]+", "_", s)
    return s[:160]


def read_split(data_path: str, split: str) -> List[Dict[str, Any]]:
    if split == "valid":
        split = "val"
    fp = os.path.join(data_path, f"{split}.json")
    with open(fp, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise TypeError(f"Expected list in {fp}, got {type(data)}")
    return data


def uniq_keep_order(xs: List[str]) -> List[str]:
    seen = set()
    out = []
    for x in xs:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out


def short_state_pp(pp: str, limit: int = 4000) -> str:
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
    ng = getattr(state, "num_goals", None)
    if isinstance(ng, int):
        return ng
    return max(1, get_state_pp(state).count("⊢"))


def theorem_id(entry: Dict[str, Any]) -> str:
    return sanitize_tag(f"{entry.get('full_name','')}_{entry.get('file_path','')}")


def is_tactic_state(x: Any) -> bool:
    return isinstance(x, TacticState)


def is_lean_error(x: Any) -> bool:
    return isinstance(x, LeanError)


def is_proof_finished(x: Any) -> bool:
    return isinstance(x, ProofFinished)


def build_prompt(state_pp: str, prev_tactics: List[str]) -> str:
    prev = "\n".join(prev_tactics[-8:]) if prev_tactics else "None"
    return (
        "You are proving a Lean 4 theorem.\n"
        "Return exactly one next tactic.\n"
        "Do not explain.\n"
        "Do not use code fences.\n"
        "Do not output multiple tactics.\n\n"
        "STATE:\n"
        f"{state_pp}\n\n"
        "PREVIOUS_TACTICS:\n"
        f"{prev}\n\n"
        "NEXT_TACTIC:\n"
    )


_CODEFENCE_RE = re.compile(r"```(?:lean|lean4)?\s*([\s\S]*?)```", re.IGNORECASE)
_BAD_EXACT = {"", "lean", "lean4", "tactic", "proof", "sorry", "admit", "by"}
_PARSE_ERR_PATTERNS = ["parse", "parser", "unexpected", "expected", "unclosed", "unterminated", "invalid syntax"]


def _balanced_pairs_ok(s: str) -> bool:
    pairs = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
    closes = {v: k for k, v in pairs.items()}
    stack = []
    for ch in s:
        if ch in pairs:
            stack.append(ch)
        elif ch in closes:
            if not stack or stack[-1] != closes[ch]:
                return False
            stack.pop()
    return len(stack) == 0


def _is_obviously_incomplete(tac: str) -> bool:
    t = tac.strip()
    if t.endswith(("[", "{", "(", "⟨", "=>", ":=", ":", ",")):
        return True
    if (t.startswith("rw [") or "rw [" in t) and "]" not in t:
        return True
    if (t.startswith("simp [") or "simp [" in t) and "]" not in t:
        return True
    return False


def clean_generated_tactic(gen_text: str) -> str:
    """
    Strips code fences, prompt-echo tokens, and malformed output from a raw
    model generation before submitting it to the Lean 4 kernel.
    """
    text = (gen_text or "").strip()
    m = _CODEFENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    tac = lines[0]
    for stop in ["```", "---", "Explanation:", "Reason:", "Output:"]:
        tac = tac.split(stop)[0].strip()
    tac = tac.strip("`").strip().strip('"').strip("'").strip()
    low = tac.lower()
    if low in _BAD_EXACT or low.startswith(("state:", "previous_tactics:", "next_tactic:", "explanation:")):
        return ""
    tac = re.sub(r"\s+", " ", tac).strip()
    if _is_obviously_incomplete(tac) or not _balanced_pairs_ok(tac) or len(tac) > 220:
        return ""
    return tac


def state_features(state_pp: str) -> Dict[str, bool]:
    """
    Extracts a small set of boolean features from the proof state text.
    These are used to guide both bootstrap tactic selection and tactic ranking.
    """
    return {
        "has_and": "∧" in state_pp,
        "has_or": "∨" in state_pp,
        "has_iff": "↔" in state_pp,
        "has_exists": "∃" in state_pp,
        "has_eq": "=" in state_pp,
        "has_order": "≤" in state_pp or "<" in state_pp,
        "many_goals": state_pp.count("⊢") > 1,
    }


def bootstrap_tactics(state_pp: str, proof: List[str]) -> List[str]:
    """
    Produces a state-aware seed list of tactics injected before model candidates.
    Tactics are selected based on the logical structure of the current goal.
    """
    f = state_features(state_pp)
    out = []
    if not proof:
        out.extend(["intro", "intros"])
    if f["has_and"] or f["has_iff"] or f["has_exists"]:
        out.extend(["constructor", "refine", "aesop?"])
    if f["has_eq"]:
        out.extend(["rfl", "simp?"])
    if f["has_order"]:
        out.extend(["linarith", "nlinarith", "omega"])
    if f["many_goals"]:
        out.extend(["all_goals simp?", "all_goals aesop?"])
    out.extend(["aesop?", "aesop", "exact?", "assumption", "ext", "positivity"])
    return uniq_keep_order(out)


def repeated_or_looping_tactic(tac: str, proof: List[str]) -> bool:
    """
    Returns True if the tactic immediately repeats the last step or has
    already appeared twice in the proof path, preventing search loops.
    """
    if not proof:
        return False
    if tac == proof[-1]:
        return True
    if proof.count(tac) >= 2:
        return True
    return False


def rank_tactics(tactics: List[str], step_idx: int, state_pp: str, proof: List[str]) -> List[str]:
    """
    Sorts candidate tactics using a heuristic score that combines goal-structure
    signals, repetition penalties, and a preferred-prefix ordering.
    Repeated or looping tactics are penalised heavily to reduce no_more_states failures.
    """
    f = state_features(state_pp)
    preferred = ["intro", "intros", "constructor", "refine", "apply", "exact", "rfl",
                 "rw ", "rw [", "simp?", "aesop?", "simp ", "simp [", "cases", "rcases",
                 "ext", "linarith", "nlinarith", "omega", "assumption", "exact?"]

    def key(t: str) -> Tuple[int, int, int]:
        score = 100
        if repeated_or_looping_tactic(t, proof):
            score += 50
        if t == "simp":
            score += 20
        if step_idx == 0 and t.startswith("intro"):
            score -= 15
        if f["has_and"] and t.startswith("constructor"):
            score -= 10
        if f["has_iff"] and t.startswith("constructor"):
            score -= 10
        if f["has_eq"] and t == "rfl":
            score -= 10
        if f["has_order"] and t in ("linarith", "nlinarith", "omega"):
            score -= 8
        pref_idx = 999
        for i, p in enumerate(preferred):
            if t.startswith(p):
                pref_idx = i
                break
        return (score, pref_idx, len(t))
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
    if get_num_goals(new) < get_num_goals(prev):
        return True
    return get_state_pp(new).strip() != get_state_pp(prev).strip()


def state_score(prev_state: Any, new_state: Any, steps: int, tactic: str) -> float:
    """
    Scores a newly reached proof state for beam ranking. Rewards goal reduction
    and state change; penalises remaining goals, verbosity, and depth.
    Small tactic-specific bonuses favour automation tactics over plain simp.
    """
    prev_goals = get_num_goals(prev_state)
    new_goals = get_num_goals(new_state)
    prev_pp = get_state_pp(prev_state).strip()
    new_pp = get_state_pp(new_state).strip()
    goal_delta = prev_goals - new_goals
    changed = 1.0 if new_pp != prev_pp else 0.0
    score = 22.0 * goal_delta + 2.5 * changed - 1.8 * new_goals - 0.0002 * len(new_pp) - 0.05 * steps
    if tactic in ("linarith", "nlinarith", "omega", "positivity"):
        score += 0.4
    if tactic in ("simp?", "aesop?", "exact?"):
        score += 0.2
    if tactic == "simp":
        score -= 0.8
    return score


def classify_lean_error(msg: str) -> str:
    """
    Classifies a Lean 4 error as syntactic ("syn") or semantic ("sem").
    This distinction drives the Rsyn / Rlog split in the error probability metrics.
    """
    low = (msg or "").lower()
    if any(p in low for p in _PARSE_ERR_PATTERNS):
        return "syn"
    return "sem"


@dataclass
class BeamNode:
    score: float
    state: Any
    proof: List[str]
    steps: int


class InternLMModel:
    """
    Wraps InternLM2.5-StepProver for tactic generation.
    Uses a dual strategy: one greedy decode for the most likely tactic,
    plus nucleus-sampled candidates for diversity.
    """

    def __init__(self, model_id: str, max_new_tokens: int):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            trust_remote_code=True,
        )
        self.model.eval()

    @torch.no_grad()
    def propose_tactics(self, prompt: str, n_candidates: int, temperature: float, top_p: float) -> List[str]:
        """
        Generates n_candidates tactics: one via greedy decoding and the rest
        via nucleus sampling. The greedy output ensures the top-probability
        tactic is always included regardless of sampling randomness.
        """
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        greedy_out = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            num_return_sequences=1,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True,
        )

        texts = []
        for s in greedy_out.sequences:
            texts.append(self.tokenizer.decode(s[input_len:], skip_special_tokens=True))

        sampled_n = max(0, n_candidates - 1)
        if sampled_n > 0:
            sample_out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=sampled_n,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                return_dict_in_generate=True,
            )
            for s in sample_out.sequences:
                texts.append(self.tokenizer.decode(s[input_len:], skip_special_tokens=True))
        return texts


def run_beam_search(dojo: Any, init_state: Any, model: InternLMModel, timeout_s: int, max_steps: int,
                    n_candidates: int, beam_size: int, max_nodes: int, temperature: float, top_p: float,
                    trace: Dict[str, Any]) -> Tuple[bool, List[str], str, Dict[str, int]]:
    """
    Beam search over the Lean 4 proof state space using InternLM2.5-StepProver.

    Extends the basic beam search with three mechanisms:
    - duplicate state detection via (state_pp, num_goals) keys to avoid redundant paths
    - loop filtering via repeated_or_looping_tactic before kernel submission
    - diversity-aware beam selection to prevent the beam collapsing onto identical last tactics
    """
    start_time = time.time()
    expanded_nodes = 0
    beams = [BeamNode(score=0.0, state=init_state, proof=[], steps=0)]
    # Track visited (state_pp, num_goals) pairs to skip already-explored states
    seen_state_keys: Set[Tuple[str, int]] = {(get_state_pp(init_state).strip(), 0)}

    metrics = {
        "Ngen": 0, "Nsyn": 0, "Nvalid": 0, "error_syn": 0, "error_sem": 0,
        "error_exception": 0, "error_invalid_model_output": 0, "proof_finished": 0,
        "no_progress_same_state": 0, "unknown_result_type": 0, "expanded_nodes": 0,
    }

    trace["steps"] = []
    trace["search"] = {
        "timeout_s": timeout_s, "max_steps": max_steps, "n_candidates": n_candidates,
        "beam_size": beam_size, "max_nodes": max_nodes, "temperature": temperature, "top_p": top_p,
    }

    for step_idx in range(max_steps):
        if time.time() - start_time > timeout_s:
            trace["final"] = {"status": "timeout", "expanded_nodes": expanded_nodes}
            return False, [], "timeout", metrics

        new_nodes: List[BeamNode] = []
        step_trace = {"step": step_idx, "beams_in": len(beams), "expanded": []}

        for b_idx, node in enumerate(beams):
            if time.time() - start_time > timeout_s or expanded_nodes >= max_nodes:
                break

            state_pp = short_state_pp(get_state_pp(node.state))
            prompt = build_prompt(state_pp, node.proof)
            candidates = bootstrap_tactics(state_pp, node.proof)

            raw = model.propose_tactics(prompt, n_candidates, temperature, top_p)
            cleaned = []
            for txt in raw:
                tac = clean_generated_tactic(txt)
                if tac:
                    cleaned.append(tac)
                else:
                    metrics["error_invalid_model_output"] += 1

            candidates = uniq_keep_order(candidates + uniq_keep_order(cleaned))
            candidates = rank_tactics(candidates, step_idx, state_pp, node.proof)[:n_candidates]

            beam_info = {
                "beam_index": b_idx,
                "num_prev_tactics": len(node.proof),
                "state_num_goals": get_num_goals(node.state),
                "tried": [],
            }

            for tac in candidates:
                if time.time() - start_time > timeout_s or expanded_nodes >= max_nodes:
                    break
                if repeated_or_looping_tactic(tac, node.proof):
                    continue

                expanded_nodes += 1
                metrics["Ngen"] += 1
                metrics["expanded_nodes"] += 1
                t0 = time.time()

                try:
                    res = dojo_apply_tactic(dojo, node.state, tac)
                except Exception as e:
                    metrics["error_exception"] += 1
                    beam_info["tried"].append({"tactic": tac, "ok": False, "kind": "exception", "error": repr(e), "dt": time.time() - t0})
                    continue

                dt = time.time() - t0

                if is_proof_finished(res):
                    metrics["Nsyn"] += 1
                    metrics["Nvalid"] += 1
                    metrics["proof_finished"] += 1
                    beam_info["tried"].append({"tactic": tac, "ok": True, "kind": "ProofFinished", "dt": dt})
                    step_trace["expanded"].append(beam_info)
                    trace["steps"].append(step_trace)
                    trace["final"] = {"status": "proved", "expanded_nodes": expanded_nodes, "proof": node.proof + [tac]}
                    return True, node.proof + [tac], "proved", metrics

                if is_lean_error(res):
                    msg = getattr(res, "msg", None) or str(res)
                    if classify_lean_error(msg) == "syn":
                        metrics["error_syn"] += 1
                    else:
                        # Syntactically valid but logically wrong: semantic hallucination
                        metrics["error_sem"] += 1
                        metrics["Nsyn"] += 1
                    beam_info["tried"].append({"tactic": tac, "ok": False, "kind": "LeanError", "error": msg, "dt": dt})
                    continue

                if is_tactic_state(res):
                    metrics["Nsyn"] += 1
                    if not progressed(node.state, res):
                        metrics["error_sem"] += 1
                        metrics["no_progress_same_state"] += 1
                        beam_info["tried"].append({"tactic": tac, "ok": False, "kind": "no_progress_same_state", "dt": dt})
                        continue

                    new_pp = get_state_pp(res).strip()
                    state_key = (new_pp, get_num_goals(res))
                    if state_key in seen_state_keys:
                        # Reached a state already explored via a different proof path — skip
                        metrics["error_sem"] += 1
                        beam_info["tried"].append({"tactic": tac, "ok": False, "kind": "duplicate_state", "dt": dt})
                        continue

                    seen_state_keys.add(state_key)
                    metrics["Nvalid"] += 1
                    sc = state_score(node.state, res, node.steps + 1, tac)
                    new_nodes.append(BeamNode(score=sc, state=res, proof=node.proof + [tac], steps=node.steps + 1))
                    beam_info["tried"].append({"tactic": tac, "ok": True, "kind": "TacticState", "new_score": sc, "new_num_goals": get_num_goals(res), "dt": dt})
                    continue

                metrics["unknown_result_type"] += 1
                beam_info["tried"].append({"tactic": tac, "ok": False, "kind": "unknown_result_type", "result_type": str(type(res)), "dt": dt})

            step_trace["expanded"].append(beam_info)

        trace["steps"].append(step_trace)

        if expanded_nodes >= max_nodes:
            trace["final"] = {"status": "max_nodes", "expanded_nodes": expanded_nodes}
            return False, [], "max_nodes", metrics
        if not new_nodes:
            trace["final"] = {"status": "no_more_states", "expanded_nodes": expanded_nodes}
            return False, [], "no_more_states", metrics

        new_nodes.sort(key=lambda n: n.score, reverse=True)

        # Diversity pass: avoid filling the beam with nodes sharing the same last tactic
        diversified: List[BeamNode] = []
        seen_last = set()
        for n in new_nodes:
            key = (n.proof[-1] if n.proof else "", get_num_goals(n.state))
            if key in seen_last and len(diversified) < max(beam_size // 2, 1):
                continue
            diversified.append(n)
            seen_last.add(key)
            if len(diversified) >= beam_size:
                break
        if len(diversified) < beam_size:
            used = {id(x) for x in diversified}
            for n in new_nodes:
                if id(n) not in used:
                    diversified.append(n)
                    if len(diversified) >= beam_size:
                        break
        beams = diversified[:beam_size]

    trace["final"] = {"status": "max_steps", "expanded_nodes": expanded_nodes}
    return False, [], "max_steps", metrics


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
    metrics: Dict[str, Any]


def entry_to_theorem(entry: Dict[str, Any]) -> Theorem:
    repo = LeanGitRepo(entry["url"], entry["commit"])
    return Theorem(repo, entry["file_path"], entry["full_name"])


def main() -> None:
    """
    Entry point: parses arguments, runs beam search evaluation over the
    specified theorem set, and writes per-theorem traces and a summary JSON
    including global Rsyn, Rlog, and P(Error) values.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--split", required=True, choices=["train", "val", "valid", "test"])
    ap.add_argument("--num-theorems", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--max-steps", type=int, default=24)
    ap.add_argument("--n-candidates", type=int, default=12)
    ap.add_argument("--beam-size", type=int, default=16)
    ap.add_argument("--max-nodes", type=int, default=5000)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    safe_mkdir("logs")
    safe_mkdir("outputs")
    model_tag = sanitize_tag(args.model_id)
    trace_dir = os.path.join("outputs", f"traces_{model_tag}")
    safe_mkdir(trace_dir)

    print(f"[{now_ts()}] device={'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"[{now_ts()}] model={args.model_id}")
    print(f"[{now_ts()}] data={args.data_path} split={args.split}")

    entries = read_split(args.data_path, args.split)
    if args.num_theorems and args.num_theorems > 0:
        entries = entries[:args.num_theorems]
    print(f"[{now_ts()}] theorems={len(entries)}")

    model = InternLMModel(model_id=args.model_id, max_new_tokens=args.max_new_tokens)

    results: List[Result] = []
    solved = 0
    total_elapsed = 0.0
    total_expanded = 0
    status_counts: Dict[str, int] = {}
    global_metrics = {
        "Ngen": 0, "Nsyn": 0, "Nvalid": 0, "error_syn": 0, "error_sem": 0,
        "error_exception": 0, "error_invalid_model_output": 0, "proof_finished": 0,
        "no_progress_same_state": 0, "unknown_result_type": 0, "expanded_nodes": 0,
    }

    for i, ent in enumerate(entries):
        t0 = time.time()
        thm_name = ent.get("full_name", "")
        file_path = ent.get("file_path", "")
        print(f"\n[{now_ts()}] ({i+1}/{len(entries)}) Theorem: {thm_name}")
        print(f"  file: {file_path}")

        trace: Dict[str, Any] = {
            "index": i,
            "theorem": {"full_name": thm_name, "file_path": file_path, "url": ent.get("url", ""), "commit": ent.get("commit", "")},
            "start_time": now_ts(),
            "model": {"model_id": args.model_id},
        }

        proved = False
        proof: List[str] = []
        status = "error"
        error_msg: Optional[str] = None
        theorem_metrics = {k: 0 for k in global_metrics}

        try:
            theorem = entry_to_theorem(ent)
            with Dojo(theorem, timeout=args.timeout) as (dojo, init_state):
                if is_proof_finished(init_state):
                    proved, proof, status = True, [], "proved"
                    theorem_metrics["proof_finished"] = 1
                    theorem_metrics["Nsyn"] = 1
                    theorem_metrics["Nvalid"] = 1
                    trace["final"] = {"status": "proved", "proof": []}
                elif is_lean_error(init_state):
                    msg = getattr(init_state, "msg", None) or str(init_state)
                    proved, proof, status = False, [], "error_init"
                    error_msg = msg
                    if classify_lean_error(msg) == "syn":
                        theorem_metrics["error_syn"] += 1
                    else:
                        theorem_metrics["error_sem"] += 1
                        theorem_metrics["Nsyn"] += 1
                    trace["final"] = {"status": "error_init", "error": msg}
                else:
                    proved, proof, status, theorem_metrics = run_beam_search(
                        dojo=dojo, init_state=init_state, model=model, timeout_s=args.timeout,
                        max_steps=args.max_steps, n_candidates=args.n_candidates, beam_size=args.beam_size,
                        max_nodes=args.max_nodes, temperature=args.temperature, top_p=args.top_p, trace=trace
                    )
        except Exception as e:
            error_msg = repr(e)
            status = "error"
            theorem_metrics["error_exception"] += 1
            trace["final"] = {"status": "exception", "error": error_msg}

        dt = time.time() - t0
        trace["end_time"] = now_ts()
        trace["elapsed_s"] = dt
        trace["metrics"] = theorem_metrics

        tr_path = os.path.join(trace_dir, f"{theorem_id(ent) or f'theorem_{i}'}.json")
        with open(tr_path, "w", encoding="utf-8") as f:
            json.dump(trace, f, ensure_ascii=False, indent=2)

        solved += int(proved)
        total_elapsed += dt
        total_expanded += theorem_metrics["expanded_nodes"]
        status_counts[status] = status_counts.get(status, 0) + 1
        for k, v in theorem_metrics.items():
            global_metrics[k] += v

        results.append(Result(i, thm_name, file_path, proved, status, dt, proof, tr_path, error_msg, theorem_metrics))
        print(f"[{now_ts()}] -> status={status} proved={proved} time={dt:.1f}s (solved so far {solved}/{i+1})")

    total = len(results)
    pass_rate = solved / total if total else 0.0
    failure_rate = 1.0 - pass_rate if total else 0.0
    avg_time_s = total_elapsed / total if total else 0.0
    avg_expanded_nodes = total_expanded / total if total else 0.0

    # Compute global Rsyn, Rlog, P(Error) across all theorems
    rsyn = global_metrics["Nsyn"] / global_metrics["Ngen"] if global_metrics["Ngen"] > 0 else 0.0
    rlog = global_metrics["Nvalid"] / global_metrics["Nsyn"] if global_metrics["Nsyn"] > 0 else 0.0
    perror = 1.0 - rlog if global_metrics["Nsyn"] > 0 else 1.0

    out_obj = {
        "meta": {
            "model_id": args.model_id, "split": args.split, "data_path": args.data_path,
            "num_theorems": total, "timestamp": now_ts(), "args": vars(args), "trace_dir": trace_dir,
        },
        "summary": {
            "solved": solved, "total": total, "pass_rate": pass_rate, "failure_rate": failure_rate,
            "avg_time_s": avg_time_s, "avg_expanded_nodes": avg_expanded_nodes, "status_counts": status_counts,
            "metrics": {**global_metrics, "R_syn": rsyn, "R_log": rlog, "P_error": perror},
        },
        "results": [asdict(r) for r in results],
    }

    safe_mkdir(os.path.dirname(args.out) or ".")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    print(f"\n[{now_ts()}] DONE")
    print(f"  Output: {args.out}")
    print(f"  PASS RATE: {solved}/{total} = {pass_rate:.2%}")


if __name__ == "__main__":
    main()
