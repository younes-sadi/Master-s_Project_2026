#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Filename   : internlm_error_conditioned_prover.py
# Description: Phase II Proposition B evaluation — extends the InternLM2.5-StepProver
#              beam search with a DPO-trained error-conditioned refiner that attempts
#              to correct failed tactics using the Lean 4 compiler error message.
#
# Dependencies: torch, transformers, peft, lean_dojo

import os
import re
import json
import time
import argparse
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from lean_dojo import Dojo, Theorem, LeanGitRepo
from lean_dojo import TacticState, LeanError, ProofFinished

try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False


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
        return json.load(f)

def uniq_keep_order(xs: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for x in xs:
        if x and x not in seen:
            seen.add(x)
            out.append(x)
    return out

def short_state_pp(pp: str, limit: int = 4000) -> str:
    pp = (pp or "").strip()
    return pp if len(pp) <= limit else pp[:limit] + "\n[TRUNCATED]\n"

def get_state_pp(state: Any) -> str:
    pp = getattr(state, "pp", "")
    return pp if isinstance(pp, str) else str(pp)

def get_num_goals(state: Any) -> int:
    ng = getattr(state, "num_goals", None)
    if isinstance(ng, int):
        return ng
    return max(1, get_state_pp(state).count("⊢"))

def theorem_id(entry: Dict[str, Any]) -> str:
    return sanitize_tag(f"{entry.get('full_name','')}_{entry.get('file_path','')}")

def is_tactic_state(x):   return isinstance(x, TacticState)
def is_lean_error(x):     return isinstance(x, LeanError)
def is_proof_finished(x): return isinstance(x, ProofFinished)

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

# Segment markers separate the three parts of the composite refiner prompt
SEG_STATE  = "<|seg_state|>"
SEG_FAILED = "<|seg_failed|>"
SEG_ERROR  = "<|seg_error|>"
SEG_TACTIC = "<|seg_tactic|>"


def build_refiner_prompt(
    state_pp:   str,
    failed_tac: str,
    error_msg:  str,
    max_state:  int = 1800,
    max_error:  int = 300,
) -> str:
    """
    Builds the composite refiner input: state ⊕ failed_tactic ⊕ error_message.
    Segment markers allow the model to distinguish proof goal from error context.
    """
    sp = (state_pp  or "").strip()[:max_state]
    ft = (failed_tac or "").strip()[:200]
    em = (error_msg  or "").strip()[:max_error]
    for prefix in ("error: ", "tactic '", "unknown identifier '"):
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


_CODEFENCE_RE       = re.compile(r"```(?:lean|lean4)?\s*([\s\S]*?)```", re.IGNORECASE)
_BAD_EXACT          = {"", "lean", "lean4", "tactic", "proof", "sorry", "admit", "by"}
_PARSE_ERR_PATTERNS = ["parse", "parser", "unexpected", "expected",
                       "unclosed", "unterminated", "invalid syntax"]


def _balanced_pairs_ok(s: str) -> bool:
    pairs  = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
    closes = {v: k for k, v in pairs.items()}
    stack: List[str] = []
    for ch in s:
        if ch in pairs:   stack.append(ch)
        elif ch in closes:
            if not stack or stack[-1] != closes[ch]: return False
            stack.pop()
    return len(stack) == 0


def _is_obviously_incomplete(tac: str) -> bool:
    t = tac.strip()
    if t.endswith(("[", "{", "(", "⟨", "=>", ":=", ":", ",")):
        return True
    if ("rw ["  in t) and "]" not in t: return True
    if ("simp [" in t) and "]" not in t: return True
    return False


def clean_generated_tactic(gen_text: str) -> str:
    """Strips code fences, segment markers, and malformed output from raw model generations."""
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
    if low in _BAD_EXACT or low.startswith(
            ("state:", "previous_tactics:", "next_tactic:", "explanation:",
             SEG_STATE.lower(), SEG_FAILED.lower(), SEG_TACTIC.lower())):
        return ""
    tac = re.sub(r"\s+", " ", tac).strip()
    if _is_obviously_incomplete(tac) or not _balanced_pairs_ok(tac) or len(tac) > 220:
        return ""
    return tac


def state_features(state_pp: str) -> Dict[str, bool]:
    """Extracts boolean features from the proof state text for tactic ranking."""
    return {
        "has_and":    "∧" in state_pp,
        "has_or":     "∨" in state_pp,
        "has_iff":    "↔" in state_pp,
        "has_exists": "∃" in state_pp,
        "has_eq":     "=" in state_pp,
        "has_order":  "≤" in state_pp or "<" in state_pp,
        "many_goals": state_pp.count("⊢") > 1,
    }


def bootstrap_tactics(state_pp: str, proof: List[str]) -> List[str]:
    """Produces a state-aware seed list of tactics injected before model candidates."""
    f = state_features(state_pp)
    out: List[str] = []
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
    if not proof: return False
    if tac == proof[-1]: return True
    if proof.count(tac) >= 2: return True
    return False


def rank_tactics(
    tactics: List[str], step_idx: int, state_pp: str, proof: List[str]
) -> List[str]:
    """Sorts candidate tactics by a heuristic score combining goal structure and repetition penalties."""
    f = state_features(state_pp)
    preferred = [
        "intro", "intros", "constructor", "refine", "apply", "exact", "rfl",
        "rw ", "simp?", "aesop?", "simp ", "cases", "rcases", "ext",
        "linarith", "nlinarith", "omega", "assumption", "exact?",
    ]
    def key(t: str) -> Tuple[int, int, int]:
        score = 100
        if repeated_or_looping_tactic(t, proof): score += 50
        if t == "simp": score += 20
        if step_idx == 0 and t.startswith("intro"): score -= 15
        if f["has_and"]   and t.startswith("constructor"): score -= 10
        if f["has_eq"]    and t == "rfl":                  score -= 10
        if f["has_order"] and t in ("linarith","nlinarith","omega"): score -= 8
        pref_idx = next((i for i, p in enumerate(preferred) if t.startswith(p)), 999)
        return (score, pref_idx, len(t))
    return sorted(tactics, key=key)


def dojo_apply_tactic(dojo: Any, state: Any, tactic: str) -> Any:
    for method in ("run_tactic", "run_tac", "run"):
        if hasattr(dojo, method):
            return getattr(dojo, method)(state, tactic)
    raise AttributeError("Dojo has no known runner.")


def progressed(prev: TacticState, new: TacticState) -> bool:
    if get_num_goals(new) < get_num_goals(prev): return True
    return get_state_pp(new).strip() != get_state_pp(prev).strip()


def state_score(prev_state: Any, new_state: Any, steps: int, tactic: str) -> float:
    """Heuristic beam score rewarding goal reduction with tactic-specific bonuses."""
    prev_goals = get_num_goals(prev_state)
    new_goals  = get_num_goals(new_state)
    new_pp     = get_state_pp(new_state).strip()
    prev_pp    = get_state_pp(prev_state).strip()
    goal_delta = prev_goals - new_goals
    changed    = 1.0 if new_pp != prev_pp else 0.0
    score = 22.0 * goal_delta + 2.5 * changed - 1.8 * new_goals \
            - 0.0002 * len(new_pp) - 0.05 * steps
    if tactic in ("linarith", "nlinarith", "omega", "positivity"): score += 0.4
    if tactic in ("simp?", "aesop?", "exact?"):                    score += 0.2
    if tactic == "simp":                                            score -= 0.8
    return score


def classify_lean_error(msg: str) -> str:
    """Classifies a Lean 4 error as syntactic ('syn') or semantic ('sem')."""
    low = (msg or "").lower()
    return "syn" if any(p in low for p in _PARSE_ERR_PATTERNS) else "sem"


def _adapter_is_healthy(ckpt_dir: str) -> bool:
    """Returns True only if the LoRA adapter tensors contain no NaN values."""
    sf_path  = os.path.join(ckpt_dir, "adapter_model.safetensors")
    bin_path = os.path.join(ckpt_dir, "adapter_model.bin")
    try:
        if os.path.isfile(sf_path):
            from safetensors.torch import load_file
            tensors = load_file(sf_path, device="cpu")
        elif os.path.isfile(bin_path):
            tensors = torch.load(bin_path, map_location="cpu")
        else:
            print("[model] No adapter tensor file – skipping adapter")
            return False
        nan_keys = [k for k, v in tensors.items()
                    if isinstance(v, torch.Tensor) and v.isnan().any()]
        if nan_keys:
            print(f"[model] WARNING: adapter has NaN in {len(nan_keys)} tensors – skipping")
            return False
        print(f"[model] adapter health check passed ({len(tensors)} tensors)")
        return True
    except Exception as e:
        print(f"[model] Cannot inspect adapter: {e} – skipping")
        return False


class ErrorConditionedRefiner:
    """
    Wraps the DPO-fine-tuned InternLM2.5-StepProver for Proposition B inference.
    Adds refine_tactic() alongside the standard propose_tactics(), allowing the
    model to attempt error-guided correction after a tactic fails.
    """

    def __init__(
        self,
        model_id:       str,
        refiner_ckpt:   str,
        max_new_tokens: int,
        skip_adapter:   bool = False,
    ):
        self.model_id       = model_id
        self.max_new_tokens = max_new_tokens

        adapter_cfg = os.path.join(refiner_ckpt, "adapter_config.json")
        adapter_available = (
            PEFT_AVAILABLE
            and os.path.isfile(adapter_cfg)
            and not skip_adapter
            and _adapter_is_healthy(refiner_ckpt)
        )

        tok_source = refiner_ckpt if adapter_available else model_id
        self.tokenizer = AutoTokenizer.from_pretrained(
            tok_source, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        base  = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=dtype,
            device_map="auto", trust_remote_code=True,
        )

        if adapter_available:
            base = PeftModel.from_pretrained(base, refiner_ckpt)
            base = base.merge_and_unload()
            print(f"[model] DPO adapter merged from {refiner_ckpt}")
        else:
            print("[model] Running BASE weights (no DPO adapter merge)")

        base.eval()
        self.model  = base
        self.device = next(base.parameters()).device

    @torch.no_grad()
    def propose_tactics(
        self,
        prompt:      str,
        n_candidates: int,
        temperature: float,
        top_p:       float,
    ) -> List[str]:
        """Generates n_candidates tactics via greedy decode + nucleus sampling."""
        inputs   = self.tokenizer(prompt, return_tensors="pt")
        inputs   = {k: v.to(self.device) for k, v in inputs.items()}
        in_len   = inputs["input_ids"].shape[1]

        greedy = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            num_return_sequences=1,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True,
        )
        texts = [self.tokenizer.decode(s[in_len:], skip_special_tokens=True)
                 for s in greedy.sequences]

        sampled_n = max(0, n_candidates - 1)
        if sampled_n > 0:
            sampled = self.model.generate(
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
            for s in sampled.sequences:
                texts.append(self.tokenizer.decode(s[in_len:], skip_special_tokens=True))
        return texts

    @torch.no_grad()
    def refine_tactic(
        self,
        state_pp:   str,
        failed_tac: str,
        error_msg:  str,
        temperature: float = 0.7,
        top_p:       float = 0.95,
    ) -> str:
        """
        Given (state, failed_tactic, error_msg), generates one corrected tactic
        using the composite error-conditioned prompt trained with DPO.
        Returns a cleaned tactic string, or empty string if generation fails cleaning.
        """
        prompt  = build_refiner_prompt(state_pp, failed_tac, error_msg)
        inputs  = self.tokenizer(
            prompt, return_tensors="pt",
            truncation=True, max_length=768,
        )
        inputs  = {k: v.to(self.device) for k, v in inputs.items()}
        in_len  = inputs["input_ids"].shape[1]

        out = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            num_return_sequences=1,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True,
        )
        raw = self.tokenizer.decode(out.sequences[0][in_len:], skip_special_tokens=True)
        return clean_generated_tactic(raw)


@dataclass
class BeamNode:
    score: float
    state: Any
    proof: List[str]
    steps: int


def run_error_conditioned_beam_search(
    dojo:            Any,
    init_state:      Any,
    model:           ErrorConditionedRefiner,
    timeout_s:       int,
    max_steps:       int,
    n_candidates:    int,
    beam_size:       int,
    max_nodes:       int,
    temperature:     float,
    top_p:           float,
    max_refine_per_step: int,
    trace:           Dict[str, Any],
) -> Tuple[bool, List[str], str, Dict[str, Any]]:
    """
    Extends model_04 beam search with error-conditioned correction.
    When a tactic produces a semantic LeanError, the refiner gets one attempt
    to generate a corrected tactic from the (state, failed_tac, error_msg) input.
    max_refine_per_step caps refiner calls per beam expansion to keep runtime bounded.
    """
    start_time     = time.time()
    expanded_nodes = 0
    beams: List[BeamNode] = [
        BeamNode(score=0.0, state=init_state, proof=[], steps=0)
    ]
    seen_state_keys: Set[Tuple[str, int]] = {
        (get_state_pp(init_state).strip(), 0)
    }

    metrics: Dict[str, Any] = {
        "Ngen": 0, "Nsyn": 0, "Nvalid": 0,
        "error_syn": 0, "error_sem": 0,
        "error_exception": 0, "error_invalid_model_output": 0,
        "proof_finished": 0, "no_progress_same_state": 0,
        "unknown_result_type": 0, "expanded_nodes": 0,
        # Proposition B specific counters
        "refiner_calls":     0,
        "refiner_successes": 0,
    }

    trace["steps"]  = []
    trace["search"] = {
        "timeout_s": timeout_s, "max_steps": max_steps,
        "n_candidates": n_candidates, "beam_size": beam_size,
        "max_nodes": max_nodes, "temperature": temperature, "top_p": top_p,
        "max_refine_per_step": max_refine_per_step,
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

            state_pp   = short_state_pp(get_state_pp(node.state))
            prompt     = build_prompt(state_pp, node.proof)
            candidates = bootstrap_tactics(state_pp, node.proof)
            raw        = model.propose_tactics(prompt, n_candidates, temperature, top_p)
            cleaned    = []
            for txt in raw:
                tac = clean_generated_tactic(txt)
                if tac: cleaned.append(tac)
                else:   metrics["error_invalid_model_output"] += 1

            candidates = uniq_keep_order(candidates + uniq_keep_order(cleaned))
            candidates = rank_tactics(candidates, step_idx, state_pp, node.proof)[:n_candidates]

            beam_info: Dict[str, Any] = {
                "beam_index": b_idx,
                "num_prev_tactics": len(node.proof),
                "state_num_goals": get_num_goals(node.state),
                "tried": [],
            }

            refine_count = 0   # cap refiner calls per beam expansion

            for tac in candidates:
                if time.time() - start_time > timeout_s or expanded_nodes >= max_nodes:
                    break
                if repeated_or_looping_tactic(tac, node.proof):
                    continue

                expanded_nodes            += 1
                metrics["Ngen"]           += 1
                metrics["expanded_nodes"] += 1
                t0 = time.time()

                try:
                    res = dojo_apply_tactic(dojo, node.state, tac)
                except Exception as e:
                    metrics["error_exception"] += 1
                    beam_info["tried"].append({
                        "tactic": tac, "ok": False,
                        "kind": "exception", "error": repr(e), "dt": time.time()-t0,
                    })
                    continue

                dt = time.time() - t0

                if is_proof_finished(res):
                    metrics["Nsyn"] += 1; metrics["Nvalid"] += 1
                    metrics["proof_finished"] += 1
                    beam_info["tried"].append({
                        "tactic": tac, "ok": True,
                        "kind": "ProofFinished", "dt": dt,
                    })
                    step_trace["expanded"].append(beam_info)
                    trace["steps"].append(step_trace)
                    trace["final"] = {
                        "status": "proved", "expanded_nodes": expanded_nodes,
                        "proof": node.proof + [tac],
                    }
                    return True, node.proof + [tac], "proved", metrics

                if is_lean_error(res):
                    msg       = getattr(res, "msg", None) or str(res)
                    err_class = classify_lean_error(msg)
                    if err_class == "syn":
                        metrics["error_syn"] += 1
                    else:
                        # Syntactically valid but logically wrong: semantic hallucination
                        metrics["Nsyn"] += 1
                        metrics["error_sem"] += 1

                    beam_info["tried"].append({
                        "tactic": tac, "ok": False,
                        "kind": "LeanError", "error_class": err_class,
                        "error": msg, "dt": dt,
                    })

                    # Only refine semantic errors — syntax errors need a structurally
                    # different tactic, not a correction from the same state.
                    if (
                        err_class == "sem"
                        and refine_count < max_refine_per_step
                        and time.time() - start_time < timeout_s - 5
                    ):
                        refine_count              += 1
                        metrics["refiner_calls"]  += 1
                        t_ref = time.time()

                        corrected = model.refine_tactic(
                            state_pp, tac, msg,
                            temperature=temperature, top_p=top_p,
                        )
                        dt_ref = time.time() - t_ref

                        if corrected and corrected != tac and \
                           not repeated_or_looping_tactic(corrected, node.proof):

                            expanded_nodes            += 1
                            metrics["Ngen"]           += 1
                            metrics["expanded_nodes"] += 1
                            t1 = time.time()

                            try:
                                res2 = dojo_apply_tactic(dojo, node.state, corrected)
                            except Exception as e2:
                                metrics["error_exception"] += 1
                                beam_info["tried"].append({
                                    "tactic": corrected, "ok": False,
                                    "kind": "refiner_exception",
                                    "original_failed": tac,
                                    "error": repr(e2), "dt": time.time()-t1,
                                })
                                continue

                            dt1 = time.time() - t1

                            if is_proof_finished(res2):
                                metrics["Nsyn"] += 1; metrics["Nvalid"] += 1
                                metrics["proof_finished"]    += 1
                                metrics["refiner_successes"] += 1
                                beam_info["tried"].append({
                                    "tactic": corrected, "ok": True,
                                    "kind": "refiner_ProofFinished",
                                    "original_failed": tac,
                                    "refiner_dt": dt_ref, "dt": dt1,
                                })
                                step_trace["expanded"].append(beam_info)
                                trace["steps"].append(step_trace)
                                trace["final"] = {
                                    "status": "proved",
                                    "expanded_nodes": expanded_nodes,
                                    "proof": node.proof + [corrected],
                                }
                                return True, node.proof + [corrected], "proved", metrics

                            if is_tactic_state(res2):
                                metrics["Nsyn"] += 1
                                if progressed(node.state, res2):
                                    new_pp    = get_state_pp(res2).strip()
                                    state_key = (new_pp, get_num_goals(res2))
                                    if state_key not in seen_state_keys:
                                        seen_state_keys.add(state_key)
                                        metrics["Nvalid"]         += 1
                                        metrics["refiner_successes"] += 1
                                        sc = state_score(
                                            node.state, res2, node.steps + 1, corrected
                                        )
                                        new_nodes.append(BeamNode(
                                            score=sc,
                                            state=res2,
                                            proof=node.proof + [corrected],
                                            steps=node.steps + 1,
                                        ))
                                        beam_info["tried"].append({
                                            "tactic": corrected, "ok": True,
                                            "kind": "refiner_TacticState",
                                            "original_failed": tac,
                                            "refiner_dt": dt_ref,
                                            "new_num_goals": get_num_goals(res2),
                                            "state_score": sc, "dt": dt1,
                                        })
                                        continue
                                metrics["error_sem"] += 1
                                beam_info["tried"].append({
                                    "tactic": corrected, "ok": False,
                                    "kind": "refiner_no_progress",
                                    "original_failed": tac,
                                    "refiner_dt": dt_ref, "dt": dt1,
                                })
                            else:
                                metrics["error_sem"] += 1
                                beam_info["tried"].append({
                                    "tactic": corrected, "ok": False,
                                    "kind": "refiner_lean_error",
                                    "original_failed": tac,
                                    "refiner_dt": dt_ref, "dt": dt1,
                                })
                    continue

                if is_tactic_state(res):
                    metrics["Nsyn"] += 1
                    if not progressed(node.state, res):
                        metrics["error_sem"] += 1
                        metrics["no_progress_same_state"] += 1
                        beam_info["tried"].append({
                            "tactic": tac, "ok": False,
                            "kind": "no_progress_same_state", "dt": dt,
                        })
                        continue

                    new_pp    = get_state_pp(res).strip()
                    state_key = (new_pp, get_num_goals(res))
                    if state_key in seen_state_keys:
                        metrics["error_sem"] += 1
                        beam_info["tried"].append({
                            "tactic": tac, "ok": False,
                            "kind": "duplicate_state", "dt": dt,
                        })
                        continue

                    seen_state_keys.add(state_key)
                    metrics["Nvalid"] += 1
                    sc = state_score(node.state, res, node.steps + 1, tac)
                    new_nodes.append(BeamNode(
                        score=sc, state=res,
                        proof=node.proof + [tac], steps=node.steps + 1,
                    ))
                    beam_info["tried"].append({
                        "tactic": tac, "ok": True,
                        "kind": "TacticState",
                        "new_num_goals": get_num_goals(res),
                        "state_score": sc, "dt": dt,
                    })
                    continue

                metrics["unknown_result_type"] += 1
                beam_info["tried"].append({
                    "tactic": tac, "ok": False,
                    "kind": "unknown_result_type",
                    "result_type": str(type(res)), "dt": dt,
                })

            step_trace["expanded"].append(beam_info)

        trace["steps"].append(step_trace)

        if expanded_nodes >= max_nodes:
            trace["final"] = {"status": "max_nodes", "expanded_nodes": expanded_nodes}
            return False, [], "max_nodes", metrics
        if not new_nodes:
            trace["final"] = {"status": "no_more_states", "expanded_nodes": expanded_nodes}
            return False, [], "no_more_states", metrics

        # Diversity-aware beam selection: avoid collapsing onto identical last tactics
        new_nodes.sort(key=lambda n: n.score, reverse=True)
        diversified: List[BeamNode] = []
        seen_last: Set[Tuple[str, int]] = set()
        for n in new_nodes:
            key = (n.proof[-1] if n.proof else "", get_num_goals(n.state))
            if key in seen_last and len(diversified) < max(beam_size // 2, 1):
                continue
            diversified.append(n)
            seen_last.add(key)
            if len(diversified) >= beam_size: break
        if len(diversified) < beam_size:
            used = {id(x) for x in diversified}
            for n in new_nodes:
                if id(n) not in used:
                    diversified.append(n)
                    if len(diversified) >= beam_size: break
        beams = diversified[:beam_size]

    trace["final"] = {"status": "max_steps", "expanded_nodes": expanded_nodes}
    return False, [], "max_steps", metrics


@dataclass
class Result:
    index:    int
    full_name: str
    file_path: str
    proved:   bool
    status:   str
    elapsed_s: float
    proof:    List[str]
    trace_path: str
    error:    Optional[str]
    metrics:  Dict[str, Any]


def entry_to_theorem(entry: Dict[str, Any]) -> Theorem:
    repo = LeanGitRepo(entry["url"], entry["commit"])
    return Theorem(repo, entry["file_path"], entry["full_name"])


def main() -> None:
    """
    Entry point: loads the error-conditioned refiner, runs beam search evaluation,
    and writes per-theorem traces and a summary JSON with refiner call statistics.
    """
    ap = argparse.ArgumentParser(
        description="Phase II-B: Error-Conditioned Refiner inference (propB)"
    )
    ap.add_argument("--data-path",       required=True)
    ap.add_argument("--split",           required=True,
                    choices=["train","val","valid","test"])
    ap.add_argument("--num-theorems",    type=int, default=100)
    ap.add_argument("--timeout",         type=int,   default=180)
    ap.add_argument("--max-steps",       type=int,   default=24)
    ap.add_argument("--n-candidates",    type=int,   default=12)
    ap.add_argument("--beam-size",       type=int,   default=16)
    ap.add_argument("--max-nodes",       type=int,   default=5000)
    ap.add_argument("--temperature",     type=float, default=0.7)
    ap.add_argument("--top-p",           type=float, default=0.95)
    ap.add_argument("--max-new-tokens",  type=int,   default=64)
    ap.add_argument("--max-refine-per-step", type=int, default=3,
                    help="Max refiner calls per beam expansion (default 3)")
    ap.add_argument("--model-id",        required=True)
    ap.add_argument("--refiner-ckpt",    required=True,
                    help="Directory with DPO-fine-tuned adapter")
    ap.add_argument("--skip-adapter",    action="store_true", default=False)
    ap.add_argument("--out",             required=True)
    args = ap.parse_args()

    safe_mkdir("logs"); safe_mkdir("outputs")
    model_tag = sanitize_tag(args.model_id)
    trace_dir = os.path.join("outputs", f"traces_{model_tag}_propB")
    safe_mkdir(trace_dir)

    print(f"[{now_ts()}] Phase II-B  model={args.model_id}")
    print(f"[{now_ts()}] refiner_ckpt={args.refiner_ckpt}")
    print(f"[{now_ts()}] max_refine_per_step={args.max_refine_per_step}")

    entries = read_split(args.data_path, args.split)
    if args.num_theorems and args.num_theorems > 0:
        entries = entries[:args.num_theorems]
    print(f"[{now_ts()}] theorems={len(entries)}")

    model = ErrorConditionedRefiner(
        model_id=args.model_id,
        refiner_ckpt=args.refiner_ckpt,
        max_new_tokens=args.max_new_tokens,
        skip_adapter=args.skip_adapter,
    )

    results: List[Result] = []
    solved        = 0
    total_elapsed = 0.0
    total_expanded = 0
    status_counts: Dict[str, int] = {}
    global_metrics: Dict[str, Any] = {
        "Ngen": 0, "Nsyn": 0, "Nvalid": 0,
        "error_syn": 0, "error_sem": 0,
        "error_exception": 0, "error_invalid_model_output": 0,
        "proof_finished": 0, "no_progress_same_state": 0,
        "unknown_result_type": 0, "expanded_nodes": 0,
        "refiner_calls": 0, "refiner_successes": 0,
    }

    for i, ent in enumerate(entries):
        t0        = time.time()
        thm_name  = ent.get("full_name", "")
        file_path = ent.get("file_path", "")
        print(f"\n[{now_ts()}] ({i+1}/{len(entries)}) Theorem: {thm_name}")
        print(f"  file: {file_path}")

        trace: Dict[str, Any] = {
            "index": i,
            "theorem": {"full_name": thm_name, "file_path": file_path,
                        "url": ent.get("url",""), "commit": ent.get("commit","")},
            "start_time": now_ts(),
            "model": {"model_id": args.model_id, "refiner_ckpt": args.refiner_ckpt},
        }

        proved = False; proof: List[str] = []
        status = "error"; error_msg: Optional[str] = None
        thm_metrics: Dict[str, Any] = {k: 0 for k in global_metrics}

        try:
            theorem = entry_to_theorem(ent)
            with Dojo(theorem, timeout=args.timeout) as (dojo, init_state):
                if is_proof_finished(init_state):
                    proved, proof, status = True, [], "proved"
                    thm_metrics["proof_finished"] = 1
                    trace["final"] = {"status": "proved", "proof": []}
                elif is_lean_error(init_state):
                    msg = getattr(init_state, "msg", None) or str(init_state)
                    proved, proof, status = False, [], "error_init"
                    error_msg = msg
                    trace["final"] = {"status": "error_init", "error": msg}
                else:
                    proved, proof, status, thm_metrics = \
                        run_error_conditioned_beam_search(
                            dojo=dojo, init_state=init_state, model=model,
                            timeout_s=args.timeout, max_steps=args.max_steps,
                            n_candidates=args.n_candidates, beam_size=args.beam_size,
                            max_nodes=args.max_nodes, temperature=args.temperature,
                            top_p=args.top_p,
                            max_refine_per_step=args.max_refine_per_step,
                            trace=trace,
                        )
        except Exception as e:
            error_msg = repr(e); status = "error"
            thm_metrics["error_exception"] += 1
            trace["final"] = {"status": "exception", "error": error_msg}

        dt = time.time() - t0
        trace.update({"end_time": now_ts(), "elapsed_s": dt, "metrics": thm_metrics})

        tr_path = os.path.join(trace_dir, f"{theorem_id(ent) or f'theorem_{i}'}.json")
        with open(tr_path, "w", encoding="utf-8") as f:
            json.dump(trace, f, ensure_ascii=False, indent=2)

        solved          += int(proved)
        total_elapsed   += dt
        total_expanded  += thm_metrics.get("expanded_nodes", 0)
        status_counts[status] = status_counts.get(status, 0) + 1
        for k, v in thm_metrics.items():
            if k in global_metrics:
                global_metrics[k] += v

        ref_calls = global_metrics["refiner_calls"]
        ref_succ  = global_metrics["refiner_successes"]
        ref_rate  = ref_succ / ref_calls if ref_calls > 0 else 0.0
        print(
            f"[{now_ts()}] -> status={status} proved={proved} time={dt:.1f}s"
            f"  (solved {solved}/{i+1})"
            f"  refiner={ref_succ}/{ref_calls} ({ref_rate:.1%})"
        )

        results.append(Result(
            i, thm_name, file_path, proved, status,
            dt, proof, tr_path, error_msg, thm_metrics,
        ))

    total     = len(results)
    pass_rate = solved / total if total else 0.0
    Ngen      = global_metrics["Ngen"]
    Nsyn      = global_metrics["Nsyn"]
    Nvalid    = global_metrics["Nvalid"]
    rsyn      = Nsyn   / Ngen if Ngen > 0 else 0.0
    rlog      = Nvalid / Nsyn if Nsyn > 0 else 0.0
    perror    = 1.0 - rlog    if Nsyn > 0 else 1.0
    ref_calls = global_metrics["refiner_calls"]
    ref_succ  = global_metrics["refiner_successes"]

    out_obj = {
        "meta": {
            "model_id": args.model_id, "refiner_ckpt": args.refiner_ckpt,
            "split": args.split, "num_theorems": total,
            "timestamp": now_ts(), "args": vars(args),
            "phase": "II-B (Error-Conditioned Refiner)",
        },
        "summary": {
            "solved": solved, "total": total,
            "pass_rate": pass_rate, "failure_rate": 1.0 - pass_rate,
            "avg_time_s": total_elapsed / total if total else 0.0,
            "avg_expanded_nodes": total_expanded / total if total else 0.0,
            "status_counts": status_counts,
            "refiner": {
                "calls":     ref_calls,
                "successes": ref_succ,
                "rate":      ref_succ / ref_calls if ref_calls > 0 else 0.0,
                "max_per_step": args.max_refine_per_step,
            },
            "metrics": {
                **{k: v for k, v in global_metrics.items()},
                "R_syn": rsyn, "R_log": rlog, "P_error": perror,
            },
        },
        "results": [asdict(r) for r in results],
    }

    safe_mkdir(os.path.dirname(args.out) or ".")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    print(f"\n[{now_ts()}] DONE")
    print(f"  Output:    {args.out}")
    print(f"  PASS RATE: {solved}/{total} = {pass_rate:.2%}")
    print(f"  Refiner:   {ref_succ}/{ref_calls} successes ({ref_succ/ref_calls:.1%})"
          if ref_calls > 0 else f"  Refiner:   0 calls")


if __name__ == "__main__":
    main()
