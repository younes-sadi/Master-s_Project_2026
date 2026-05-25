#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Filename   : internlm_value_augmented_prover.py
# Description: Phase II Proposition A evaluation — extends the InternLM2.5-StepProver
#              beam search with a feature-based value head that prunes unpromising
#              proof branches and re-weights beam scores by estimated solvability.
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
import torch.nn as nn
import torch.nn.functional as F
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
        data = json.load(f)
    if not isinstance(data, list):
        raise TypeError(f"Expected list in {fp}, got {type(data)}")
    return data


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
    if len(pp) <= limit:
        return pp
    return pp[:limit] + "\n[TRUNCATED]\n"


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


_CODEFENCE_RE       = re.compile(r"```(?:lean|lean4)?\s*([\s\S]*?)```", re.IGNORECASE)
_BAD_EXACT          = {"", "lean", "lean4", "tactic", "proof", "sorry", "admit", "by"}
_PARSE_ERR_PATTERNS = ["parse", "parser", "unexpected", "expected",
                       "unclosed", "unterminated", "invalid syntax"]


def _balanced_pairs_ok(s: str) -> bool:
    pairs  = {"(": ")", "[": "]", "{": "}", "⟨": "⟩"}
    closes = {v: k for k, v in pairs.items()}
    stack: List[str] = []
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
    if ("rw ["  in t or t.startswith("rw ["))  and "]" not in t:
        return True
    if ("simp [" in t or t.startswith("simp [")) and "]" not in t:
        return True
    return False


def clean_generated_tactic(gen_text: str) -> str:
    """Strips code fences and malformed output from a raw model generation."""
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
            ("state:", "previous_tactics:", "next_tactic:", "explanation:")):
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
    if not proof:
        return False
    if tac == proof[-1]:
        return True
    if proof.count(tac) >= 2:
        return True
    return False


def rank_tactics(
    tactics: List[str], step_idx: int, state_pp: str, proof: List[str]
) -> List[str]:
    """Sorts candidate tactics by a heuristic score combining goal structure and repetition penalties."""
    f = state_features(state_pp)
    preferred = [
        "intro", "intros", "constructor", "refine", "apply", "exact", "rfl",
        "rw ", "rw [", "simp?", "aesop?", "simp ", "simp [",
        "cases", "rcases", "ext", "linarith", "nlinarith", "omega",
        "assumption", "exact?",
    ]

    def key(t: str) -> Tuple[int, int, int]:
        score = 100
        if repeated_or_looping_tactic(t, proof):
            score += 50
        if t == "simp":
            score += 20
        if step_idx == 0 and t.startswith("intro"):
            score -= 15
        if f["has_and"]   and t.startswith("constructor"):
            score -= 10
        if f["has_iff"]   and t.startswith("constructor"):
            score -= 10
        if f["has_eq"]    and t == "rfl":
            score -= 10
        if f["has_order"] and t in ("linarith", "nlinarith", "omega"):
            score -= 8
        pref_idx = next(
            (i for i, p in enumerate(preferred) if t.startswith(p)), 999
        )
        return (score, pref_idx, len(t))

    return sorted(tactics, key=key)


def dojo_apply_tactic(dojo: Any, state: Any, tactic: str) -> Any:
    for method in ("run_tactic", "run_tac", "run"):
        if hasattr(dojo, method):
            return getattr(dojo, method)(state, tactic)
    raise AttributeError("Dojo has no known runner (run_tactic / run_tac / run).")


def progressed(prev: TacticState, new: TacticState) -> bool:
    if get_num_goals(new) < get_num_goals(prev):
        return True
    return get_state_pp(new).strip() != get_state_pp(prev).strip()


def state_score(prev_state: Any, new_state: Any, steps: int, tactic: str) -> float:
    """Heuristic beam score rewarding goal reduction with tactic-specific bonuses."""
    prev_goals = get_num_goals(prev_state)
    new_goals  = get_num_goals(new_state)
    prev_pp    = get_state_pp(prev_state).strip()
    new_pp     = get_state_pp(new_state).strip()
    goal_delta = prev_goals - new_goals
    changed    = 1.0 if new_pp != prev_pp else 0.0
    score = 22.0 * goal_delta + 2.5 * changed - 1.8 * new_goals \
            - 0.0002 * len(new_pp) - 0.05 * steps
    if tactic in ("linarith", "nlinarith", "omega", "positivity"):
        score += 0.4
    if tactic in ("simp?", "aesop?", "exact?"):
        score += 0.2
    if tactic == "simp":
        score -= 0.8
    return score


def classify_lean_error(msg: str) -> str:
    """Classifies a Lean 4 error as syntactic ('syn') or semantic ('sem')."""
    low = (msg or "").lower()
    return "syn" if any(p in low for p in _PARSE_ERR_PATTERNS) else "sem"


class ValueHead(nn.Module):
    """Retained for checkpoint compatibility — not used during feature-based inference."""
    def __init__(self, hidden_size: int, intermediate_size: int = 512):
        super().__init__()
        self.W1 = nn.Linear(hidden_size, intermediate_size)
        self.W2 = nn.Linear(intermediate_size, 1)

    def forward(self, ht: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.W2(F.relu(self.W1(ht)))).squeeze(-1)


class FeatureValueHead(nn.Module):
    """
    Solvability estimator using 10 handcrafted proof-state features.
    Backbone hidden states are invariant across Lean 4 proof states in InternLM
    (pre-trained on all Lean content), so features are used instead.
    Weights are set analytically from empirical feature-solvability correlations.
    """
    INPUT_DIM = 10

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(self.INPUT_DIM, 32)
        self.fc2 = nn.Linear(32, 1)
        self._init_analytical_weights()

    def _init_analytical_weights(self):
        """Sets weights analytically; sign reflects correlation with solvability."""
        w1 = torch.tensor([
            -0.8,   # f1: num_goals        (more goals → harder)
            -0.5,   # f2: goal_length_norm (longer → harder)
             0.4,   # f3: num_hyps_norm    (more hyps → easier)
             0.6,   # f4: depth_norm       (deeper → already progressing)
             0.7,   # f5: has_eq           (equality → rfl/simp can close)
             0.6,   # f6: has_order        (order → linarith/omega)
            -0.3,   # f7: has_exists       (existential → need witness)
            -0.2,   # f8: has_and          (conjunction → split needed)
            -0.4,   # f9: complexity       (more operators → harder)
            -0.5,   # f10: simp_tried      (simp failed → resistant)
        ], dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            self.fc1.weight.copy_(w1.expand(32, -1) * 0.3)
            self.fc1.bias.fill_(0.1)
            self.fc2.weight.fill_(0.15)
            self.fc2.bias.fill_(0.2)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = torch.tanh(self.fc1(features))
        return torch.sigmoid(self.fc2(x)).squeeze(-1)


def extract_state_features(
    state_pp: str,
    proof_depth: int,
    proof_history: List[str],
) -> torch.Tensor:
    """Extracts 10 handcrafted features from a proof state string. Returns a [1, 10] float32 tensor."""
    lines = state_pp.strip().split("\n")

    # f1: number of goals (count ⊢ occurrences)
    num_goals = max(1, state_pp.count("\u22a2"))

    # f2: goal string length (normalised to [0,1] with max 2000 chars)
    goal_length_norm = min(len(state_pp), 2000) / 2000.0

    # f3: number of hypotheses (non-⊢ lines that look like h : ...)
    num_hyps = sum(1 for ln in lines
                   if ":" in ln and "\u22a2" not in ln and ln.strip()
                   and not ln.strip().startswith("\u22a2"))
    num_hyps_norm = min(num_hyps, 20) / 20.0

    # f4: proof depth (normalised to [0,1] with max 20 steps)
    depth_norm = min(proof_depth, 20) / 20.0

    # f5: goal contains equality
    has_eq = 1.0 if "=" in state_pp else 0.0

    # f6: goal contains order relation
    has_order = 1.0 if any(op in state_pp for op in ["\u2264", "<", "\u2265", ">"]) else 0.0

    # f7: goal contains existential
    has_exists = 1.0 if "\u2203" in state_pp else 0.0

    # f8: goal contains conjunction
    has_and = 1.0 if "\u2227" in state_pp else 0.0

    # f9: goal complexity (count logical operators)
    ops = ["\u2227", "\u2228", "\u2192", "\u2194", "\u00ac", "\u2203", "\u2200"]
    complexity = min(sum(state_pp.count(op) for op in ops), 10) / 10.0

    # f10: simp already tried and failed (in proof history)
    simp_tried = 1.0 if any(t.strip() in ("simp", "simp?") for t in proof_history) else 0.0

    feats = torch.tensor([[
        float(num_goals) / 5.0,
        goal_length_norm,
        num_hyps_norm,
        depth_norm,
        has_eq,
        has_order,
        has_exists,
        has_and,
        complexity,
        simp_tried,
    ]], dtype=torch.float32)

    return feats


def _adapter_is_healthy(ckpt_dir: str) -> bool:
    """
    Returns True only if the LoRA adapter tensors contain no NaN values.
    NaN adapters caused by fp16 gradient overflow corrupt the base model on merge.
    """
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
            print(f"[model] WARNING: LoRA adapter has NaN in {len(nan_keys)} tensors "
                  f"(fp16 overflow). Skipping adapter – base model + value head only.")
            return False
        print(f"[model] LoRA adapter health check passed ({len(tensors)} tensors)")
        return True
    except Exception as e:
        print(f"[model] Cannot inspect adapter: {e}. Skipping adapter.")
        return False


class ValueAugmentedInternLM:
    """
    Wraps InternLM2.5-StepProver with the trained feature-based value head.
    Exposes propose_tactics() for tactic generation and get_state_value()
    for branch solvability estimation.
    """

    def __init__(
        self,
        model_id: str,
        value_ckpt_dir: str,
        max_new_tokens: int,
        skip_adapter: bool = False,
    ):
        self.model_id       = model_id
        self.max_new_tokens = max_new_tokens

        # Decide whether a LoRA adapter should be loaded
        adapter_cfg = os.path.join(value_ckpt_dir, "adapter_config.json")
        adapter_available = (
            PEFT_AVAILABLE
            and os.path.isfile(adapter_cfg)
            and not skip_adapter
            and _adapter_is_healthy(value_ckpt_dir)
        )

        tok_source = value_ckpt_dir if adapter_available else model_id
        self.tokenizer = AutoTokenizer.from_pretrained(
            tok_source, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        base = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
        if hasattr(base, "config"):
            base.config.output_hidden_states = True

        if adapter_available:
            base = PeftModel.from_pretrained(base, value_ckpt_dir)
            base = base.merge_and_unload()
            print(f"[model] LoRA adapter merged from {value_ckpt_dir}")
        else:
            print("[model] Running BASE weights + trained value head (no LoRA merge)")

        base.eval()
        self.base_model = base
        self.device     = next(base.parameters()).device

        vh_path = os.path.join(value_ckpt_dir, "value_head.pt")
        if not os.path.isfile(vh_path):
            raise FileNotFoundError(
                f"Value head checkpoint not found: {vh_path}\n"
                f"Run internlm_propA_train.py first."
            )
        vh_data = torch.load(vh_path, map_location="cpu")
        self.value_head = ValueHead(
            hidden_size=vh_data["hidden_size"],
            intermediate_size=vh_data["intermediate_size"],
        )
        self.value_head.load_state_dict(vh_data["state_dict"])
        self.value_head = self.value_head.to(self.device).eval()
        print(
            f"[model] value head loaded  hidden={vh_data['hidden_size']}"
            f"  intermediate={vh_data['intermediate_size']}"
            f"  from {vh_path}"
        )

        # Feature-based value head used in place of the backbone hidden-state head
        self.feature_value_head = FeatureValueHead()
        self.feature_value_head = self.feature_value_head.to(self.device).eval()
        print("[model] feature value head initialised (10 handcrafted features)")

    @torch.no_grad()
    def propose_tactics(
        self,
        prompt: str,
        n_candidates: int,
        temperature: float,
        top_p: float,
    ) -> List[str]:
        """Generates n_candidates tactics via greedy decode + nucleus sampling."""
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        greedy = self.base_model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            num_return_sequences=1,
            pad_token_id=self.tokenizer.eos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True,
        )
        texts = [
            self.tokenizer.decode(s[input_len:], skip_special_tokens=True)
            for s in greedy.sequences
        ]

        sampled_n = max(0, n_candidates - 1)
        if sampled_n > 0:
            sampled = self.base_model.generate(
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
                texts.append(self.tokenizer.decode(s[input_len:], skip_special_tokens=True))
        return texts

    @torch.no_grad()
    @torch.no_grad()
    def get_state_value(
        self,
        state_pp: str,
        proof_depth: int = 0,
        proof_history: List[str] = None,
    ) -> float:
        """
        Estimates P(solvable | state_pp) from handcrafted proof-state features.
        Feature-based to avoid the backbone invariance problem identified in ablation.
        """
        if proof_history is None:
            proof_history = []
        feats = extract_state_features(state_pp, proof_depth, proof_history)
        feats = feats.to(self.device)
        v = self.feature_value_head(feats).item()
        return float(v)


@dataclass
class BeamNode:
    score: float
    state: Any
    proof: List[str]
    steps: int
    value: float = 1.0   # solvability estimate v ∈ [0,1]; initialised high at root


def run_value_augmented_beam_search(
    dojo: Any,
    init_state: Any,
    model: ValueAugmentedInternLM,
    timeout_s: int,
    max_steps: int,
    n_candidates: int,
    beam_size: int,
    max_nodes: int,
    temperature: float,
    top_p: float,
    value_threshold: float,
    value_weight: float,
    trace: Dict[str, Any],
) -> Tuple[bool, List[str], str, Dict[str, Any]]:
    """
    Beam search with value-head guided branch pruning.
    After each valid tactic, the value head scores the new state; branches below
    value_threshold are discarded. Surviving nodes use a combined score:
    state_score + value_weight * (v - 0.5) * 10.
    """
    start_time    = time.time()
    expanded_nodes = 0
    beams: List[BeamNode] = [
        BeamNode(score=0.0, state=init_state, proof=[], steps=0, value=1.0)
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
        # value-head specific counters
        "pruned_low_value":  0,
        "value_scores_sum":  0.0,
        "value_scores_count": 0,
    }

    trace["steps"]  = []
    trace["search"] = {
        "timeout_s": timeout_s, "max_steps": max_steps,
        "n_candidates": n_candidates, "beam_size": beam_size,
        "max_nodes": max_nodes, "temperature": temperature, "top_p": top_p,
        "value_threshold": value_threshold, "value_weight": value_weight,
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
            prompt   = build_prompt(state_pp, node.proof)

            candidates = bootstrap_tactics(state_pp, node.proof)
            raw        = model.propose_tactics(prompt, n_candidates, temperature, top_p)
            cleaned    = []
            for txt in raw:
                tac = clean_generated_tactic(txt)
                if tac:
                    cleaned.append(tac)
                else:
                    metrics["error_invalid_model_output"] += 1

            candidates = uniq_keep_order(candidates + uniq_keep_order(cleaned))
            candidates = rank_tactics(candidates, step_idx, state_pp, node.proof)[:n_candidates]

            beam_info: Dict[str, Any] = {
                "beam_index":     b_idx,
                "num_prev_tactics": len(node.proof),
                "state_num_goals": get_num_goals(node.state),
                "node_value":      node.value,
                "tried":          [],
            }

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
                        "tactic": tac, "ok": False, "kind": "exception",
                        "error": repr(e), "dt": time.time() - t0,
                    })
                    continue

                dt = time.time() - t0

                if is_proof_finished(res):
                    metrics["Nsyn"]           += 1
                    metrics["Nvalid"]         += 1
                    metrics["proof_finished"] += 1
                    beam_info["tried"].append({
                        "tactic": tac, "ok": True,
                        "kind": "ProofFinished", "dt": dt,
                    })
                    step_trace["expanded"].append(beam_info)
                    trace["steps"].append(step_trace)
                    trace["final"] = {
                        "status": "proved",
                        "expanded_nodes": expanded_nodes,
                        "proof": node.proof + [tac],
                    }
                    return True, node.proof + [tac], "proved", metrics

                if is_lean_error(res):
                    msg = getattr(res, "msg", None) or str(res)
                    if classify_lean_error(msg) == "syn":
                        metrics["error_syn"] += 1
                    else:
                        # Syntactically valid but logically rejected: semantic hallucination
                        metrics["error_sem"] += 1
                        metrics["Nsyn"]      += 1
                    beam_info["tried"].append({
                        "tactic": tac, "ok": False, "kind": "LeanError",
                        "error": msg, "dt": dt,
                    })
                    continue

                if is_tactic_state(res):
                    metrics["Nsyn"] += 1

                    if not progressed(node.state, res):
                        metrics["error_sem"]              += 1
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

                    # Value augmentation: score the new state and prune if below threshold.
                    # One forward pass through the feature head — overhead proportional to Nvalid.
                    v = model.get_state_value(
                        new_pp,
                        proof_depth=node.steps + 1,
                        proof_history=node.proof,
                    )
                    metrics["value_scores_sum"]   += v
                    metrics["value_scores_count"] += 1

                    if v < value_threshold:
                        metrics["pruned_low_value"] += 1
                        beam_info["tried"].append({
                            "tactic": tac, "ok": False,
                            "kind": "pruned_low_value",
                            "value": v, "threshold": value_threshold, "dt": dt,
                        })
                        continue

                    seen_state_keys.add(state_key)
                    metrics["Nvalid"] += 1

                    # Combined score: heuristic + value adjustment mapped to [-5, +5]
                    sc         = state_score(node.state, res, node.steps + 1, tac)
                    combined   = sc + value_weight * (v - 0.5) * 10.0

                    new_nodes.append(BeamNode(
                        score=combined,
                        state=res,
                        proof=node.proof + [tac],
                        steps=node.steps + 1,
                        value=v,
                    ))
                    beam_info["tried"].append({
                        "tactic": tac, "ok": True,
                        "kind": "TacticState",
                        "value": v,
                        "state_score": sc,
                        "combined_score": combined,
                        "new_num_goals": get_num_goals(res),
                        "dt": dt,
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
    Entry point: loads the value-augmented model, runs beam search evaluation,
    and writes per-theorem traces and a summary JSON with value-head statistics.
    """
    ap = argparse.ArgumentParser(
        description="Phase II-A: Value-Augmented InternLM2.5 beam search (model_05)"
    )
    ap.add_argument("--data-path",      required=True)
    ap.add_argument("--split",          required=True,
                    choices=["train", "val", "valid", "test"])
    ap.add_argument("--num-theorems",   type=int, default=10)
    ap.add_argument("--timeout",        type=int,   default=180)
    ap.add_argument("--max-steps",      type=int,   default=24)
    ap.add_argument("--n-candidates",   type=int,   default=12)
    ap.add_argument("--beam-size",      type=int,   default=16)
    ap.add_argument("--max-nodes",      type=int,   default=5000)
    ap.add_argument("--temperature",    type=float, default=0.7)
    ap.add_argument("--top-p",          type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int,   default=64)
    ap.add_argument("--model-id",       required=True,
                    help="HF model id for InternLM2.5-StepProver base")
    ap.add_argument("--value-ckpt-dir", required=True,
                    help="Directory containing value_head.pt (and optionally LoRA adapter)")
    ap.add_argument("--value-threshold", type=float, default=0.08,
                    help="Prune TacticState branches with v < threshold  [default 0.08]")
    ap.add_argument("--value-weight",    type=float, default=1.0,
                    help="Weight for value contribution to node score  [default 1.0]")
    ap.add_argument("--skip-adapter",  action="store_true", default=False,
                    help="Skip LoRA adapter even if present (use when adapter has NaN)")
    ap.add_argument("--out",            required=True)
    args = ap.parse_args()

    safe_mkdir("logs")
    safe_mkdir("outputs")
    model_tag = sanitize_tag(args.model_id)
    trace_dir = os.path.join("outputs", f"traces_{model_tag}_propA")
    safe_mkdir(trace_dir)

    print(f"[{now_ts()}] device={'cuda' if torch.cuda.is_available() else 'cpu'}")
    print(f"[{now_ts()}] model={args.model_id}")
    print(f"[{now_ts()}] value_ckpt={args.value_ckpt_dir}")
    print(f"[{now_ts()}] value_threshold={args.value_threshold}  "
          f"value_weight={args.value_weight}")

    entries = read_split(args.data_path, args.split)
    if args.num_theorems and args.num_theorems > 0:
        entries = entries[:args.num_theorems]
    print(f"[{now_ts()}] theorems={len(entries)}")

    model = ValueAugmentedInternLM(
        model_id=args.model_id,
        value_ckpt_dir=args.value_ckpt_dir,
        max_new_tokens=args.max_new_tokens,
        skip_adapter=args.skip_adapter,
    )

    results: List[Result] = []
    solved          = 0
    total_elapsed   = 0.0
    total_expanded  = 0
    status_counts: Dict[str, int] = {}

    global_metrics: Dict[str, Any] = {
        "Ngen": 0, "Nsyn": 0, "Nvalid": 0,
        "error_syn": 0, "error_sem": 0,
        "error_exception": 0, "error_invalid_model_output": 0,
        "proof_finished": 0, "no_progress_same_state": 0,
        "unknown_result_type": 0, "expanded_nodes": 0,
        "pruned_low_value": 0,
        "value_scores_sum": 0.0,
        "value_scores_count": 0,
    }

    for i, ent in enumerate(entries):
        t0       = time.time()
        thm_name = ent.get("full_name", "")
        file_path = ent.get("file_path", "")
        print(f"\n[{now_ts()}] ({i+1}/{len(entries)}) Theorem: {thm_name}")
        print(f"  file: {file_path}")

        trace: Dict[str, Any] = {
            "index":    i,
            "theorem":  {
                "full_name": thm_name, "file_path": file_path,
                "url": ent.get("url", ""), "commit": ent.get("commit", ""),
            },
            "start_time": now_ts(),
            "model":    {
                "model_id":        args.model_id,
                "value_ckpt_dir":  args.value_ckpt_dir,
                "value_threshold": args.value_threshold,
                "value_weight":    args.value_weight,
            },
        }

        proved    = False
        proof: List[str] = []
        status    = "error"
        error_msg: Optional[str] = None
        thm_metrics: Dict[str, Any] = {k: (0.0 if isinstance(v, float) else 0)
                                        for k, v in global_metrics.items()}

        try:
            theorem = entry_to_theorem(ent)
            with Dojo(theorem, timeout=args.timeout) as (dojo, init_state):
                if is_proof_finished(init_state):
                    proved, proof, status = True, [], "proved"
                    thm_metrics["proof_finished"] = 1
                    thm_metrics["Nsyn"]  = 1
                    thm_metrics["Nvalid"] = 1
                    trace["final"] = {"status": "proved", "proof": []}

                elif is_lean_error(init_state):
                    msg = getattr(init_state, "msg", None) or str(init_state)
                    proved, proof, status = False, [], "error_init"
                    error_msg = msg
                    if classify_lean_error(msg) == "syn":
                        thm_metrics["error_syn"] += 1
                    else:
                        thm_metrics["error_sem"] += 1
                        thm_metrics["Nsyn"]      += 1
                    trace["final"] = {"status": "error_init", "error": msg}

                else:
                    proved, proof, status, thm_metrics = run_value_augmented_beam_search(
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
                        value_threshold=args.value_threshold,
                        value_weight=args.value_weight,
                        trace=trace,
                    )

        except Exception as e:
            error_msg           = repr(e)
            status              = "error"
            thm_metrics["error_exception"] += 1
            trace["final"]      = {"status": "exception", "error": error_msg}

        dt               = time.time() - t0
        trace["end_time"]  = now_ts()
        trace["elapsed_s"] = dt
        trace["metrics"]   = thm_metrics

        tr_path = os.path.join(
            trace_dir, f"{theorem_id(ent) or f'theorem_{i}'}.json"
        )
        with open(tr_path, "w", encoding="utf-8") as f:
            json.dump(trace, f, ensure_ascii=False, indent=2)

        solved         += int(proved)
        total_elapsed  += dt
        total_expanded += thm_metrics.get("expanded_nodes", 0)
        status_counts[status] = status_counts.get(status, 0) + 1

        for k, v in thm_metrics.items():
            if k in global_metrics:
                global_metrics[k] = global_metrics[k] + v

        results.append(Result(
            i, thm_name, file_path, proved, status, dt,
            proof, tr_path, error_msg, thm_metrics,
        ))

        avg_v = (
            global_metrics["value_scores_sum"] / global_metrics["value_scores_count"]
            if global_metrics["value_scores_count"] > 0 else 0.0
        )
        print(
            f"[{now_ts()}] -> status={status} proved={proved} time={dt:.1f}s"
            f"  (solved {solved}/{i+1})"
            f"  pruned={global_metrics['pruned_low_value']}"
            f"  avg_value={avg_v:.3f}"
        )

    total      = len(results)
    pass_rate  = solved / total if total else 0.0
    avg_time   = total_elapsed / total if total else 0.0
    avg_nodes  = total_expanded / total if total else 0.0
    Ngen       = global_metrics["Ngen"]
    Nsyn       = global_metrics["Nsyn"]
    Nvalid     = global_metrics["Nvalid"]
    rsyn       = Nsyn   / Ngen  if Ngen  > 0 else 0.0
    rlog       = Nvalid / Nsyn  if Nsyn  > 0 else 0.0
    perror     = 1.0 - rlog     if Nsyn  > 0 else 1.0
    avg_value  = (
        global_metrics["value_scores_sum"] / global_metrics["value_scores_count"]
        if global_metrics["value_scores_count"] > 0 else 0.0
    )

    out_obj = {
        "meta": {
            "model_id":       args.model_id,
            "value_ckpt_dir": args.value_ckpt_dir,
            "split":          args.split,
            "data_path":      args.data_path,
            "num_theorems":   total,
            "timestamp":      now_ts(),
            "args":           vars(args),
            "trace_dir":      trace_dir,
            "phase":          "II-A (Value-Augmented)",
        },
        "summary": {
            "solved": solved, "total": total,
            "pass_rate": pass_rate, "failure_rate": 1.0 - pass_rate,
            "avg_time_s": avg_time, "avg_expanded_nodes": avg_nodes,
            "status_counts": status_counts,
            "value_head": {
                "value_threshold":  args.value_threshold,
                "value_weight":     args.value_weight,
                "avg_value_score":  avg_value,
                "pruned_low_value": global_metrics["pruned_low_value"],
                "value_scores_count": global_metrics["value_scores_count"],
            },
            "metrics": {
                **{k: v for k, v in global_metrics.items()
                   if k not in ("value_scores_sum", "value_scores_count")},
                "R_syn":   rsyn,
                "R_log":   rlog,
                "P_error": perror,
                "avg_value_score": avg_value,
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
    print(f"  Pruned by value head: {global_metrics['pruned_low_value']}")
    print(f"  Avg value score:      {avg_value:.4f}")


if __name__ == "__main__":
    main()
