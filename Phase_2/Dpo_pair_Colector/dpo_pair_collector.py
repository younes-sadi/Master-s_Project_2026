#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Filename   : dpo_pair_collector.py
# Description: Collects real Lean 4 error pairs for DPO training (Proposition B).
#              For each traced proof step, applies wrong tactics at the real proof
#              state to capture genuine kernel error messages as (state, failed_tactic,
#              error_msg, correct_tactic) quadruples.
#
# Dependencies: lean_dojo, loguru

import os
import json
import random
import argparse
import hashlib
import time
from typing import List, Dict, Any, Optional, Tuple

from loguru import logger
from lean_dojo import LeanGitRepo, Theorem, Pos, Dojo, is_available_in_cache
from lean_dojo import TacticState, LeanError, ProofFinished


# Plausible-looking but often-wrong tactics that produce informative Lean 4 error messages.
# Real kernel errors from these tactics are more useful for DPO than synthetic ones.
WRONG_TACTICS = [
    "exact h",
    "apply h",
    "rw [add_comm]",
    "simp [h]",
    "linarith",
    "omega",
    "ring",
    "norm_num",
    "aesop",
    "tauto",
    "contradiction",
    "trivial",
    "rfl",
    "exact rfl",
    "simp only []",
    "intro h",
    "cases h",
    "constructor",
    "apply And.intro",
    "exact ⟨rfl, rfl⟩",
]


def load_theorems(data_path: str, split: str, num_theorems: int, seed: int = 42):
    """
    Loads theorems that have traced tactics and applies a deterministic shuffle
    so the selected subset is reproducible across runs.
    """
    fp = os.path.join(data_path, f"{split}.json")
    logger.info(f"Loading {fp}")
    with open(fp) as f:
        data = json.load(f)

    # Only theorems with traced_tactics can provide (state, correct_tactic) pairs
    data = [e for e in data if e.get("traced_tactics")]

    rng = random.Random(seed)
    rng.shuffle(data)

    if num_theorems > 0:
        data = data[:num_theorems]

    logger.info(f"Selected {len(data)} theorems with traced tactics")
    return data


def try_tactic(dojo: Any, state: Any, tactic: str) -> Tuple[bool, str]:
    """Applies a tactic to a state and returns (is_error, error_message)."""
    try:
        for method in ("run_tactic", "run_tac", "run"):
            if hasattr(dojo, method):
                res = getattr(dojo, method)(state, tactic)
                break
        else:
            return True, "no runner"

        if isinstance(res, LeanError):
            msg = getattr(res, "msg", None) or str(res)
            return True, msg.strip()[:400]
        return False, ""
    except Exception as e:
        return True, repr(e)[:200]


def collect_pairs_for_theorem(
    entry: Dict[str, Any],
    wrong_tactics: List[str],
    rng: random.Random,
    max_pairs_per_theorem: int = 8,
) -> List[Dict[str, Any]]:
    """
    Produces real DPO pairs for one theorem by applying wrong tactics at each
    traced proof state and recording the genuine Lean 4 kernel error messages.
    """
    pairs = []

    try:
        repo    = LeanGitRepo(entry["url"], entry["commit"])
        theorem = Theorem(repo, entry["file_path"], entry["full_name"])
        traced  = entry.get("traced_tactics", [])

        if not traced:
            return []

        if not is_available_in_cache(repo):
            return []

        timeout = 60

        with Dojo(theorem, timeout=timeout) as (dojo, init_state):
            if not isinstance(init_state, TacticState):
                return []

            current_state = init_state

            for step_idx, tt in enumerate(traced):
                if len(pairs) >= max_pairs_per_theorem:
                    break

                correct_tac = (tt.get("tactic") or "").strip()
                state_pp    = getattr(current_state, "pp", "").strip()

                if not correct_tac or not state_pp:
                    break

                # Exclude trivial or incomplete tactics from the corrected label
                if correct_tac.lower() in {"sorry", "admit", ""}:
                    break

                # Apply wrong tactics at the current state to elicit real error messages
                wrong_subset = rng.sample(wrong_tactics, min(6, len(wrong_tactics)))
                for wrong_tac in wrong_subset:
                    if wrong_tac == correct_tac:
                        continue
                    is_err, err_msg = try_tactic(dojo, current_state, wrong_tac)
                    if is_err and err_msg and "sorry" not in err_msg.lower():
                        pairs.append({
                            "state_pp":      state_pp[:2000],
                            "failed_tactic": wrong_tac,
                            "error_msg":     err_msg,
                            "correct_tactic": correct_tac,
                            "theorem":       entry["full_name"],
                            "step_idx":      step_idx,
                        })
                        if len(pairs) >= max_pairs_per_theorem:
                            break

                # Advance proof state using the verified correct tactic
                try:
                    for method in ("run_tactic", "run_tac", "run"):
                        if hasattr(dojo, method):
                            res = getattr(dojo, method)(current_state, correct_tac)
                            break
                    if isinstance(res, ProofFinished):
                        break
                    elif isinstance(res, TacticState):
                        current_state = res
                    else:
                        break
                except Exception:
                    break

    except Exception as e:
        logger.warning(f"Failed {entry.get('full_name', '?')}: {e}")

    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path",              required=True)
    ap.add_argument("--split",                  default="train")
    ap.add_argument("--num-theorems",           type=int, default=2000)
    ap.add_argument("--wrong-tactics-per-state",type=int, default=4)
    ap.add_argument("--max-pairs-per-theorem",  type=int, default=8)
    ap.add_argument("--seed",                   type=int, default=42)
    ap.add_argument("--out",                    required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    data    = load_theorems(args.data_path, args.split, args.num_theorems, args.seed)
    all_pairs: List[Dict[str, Any]] = []
    t0 = time.time()

    for i, entry in enumerate(data):
        pairs = collect_pairs_for_theorem(
            entry,
            WRONG_TACTICS,
            rng,
            max_pairs_per_theorem=args.max_pairs_per_theorem,
        )
        all_pairs.extend(pairs)

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t0
            logger.info(
                f"({i+1}/{len(data)}) theorems processed  "
                f"pairs_so_far={len(all_pairs)}  "
                f"elapsed={elapsed:.0f}s  "
                f"eta={(elapsed/(i+1))*(len(data)-i-1):.0f}s"
            )

    elapsed = time.time() - t0
    logger.info(f"Done. Total pairs: {len(all_pairs)}  Time: {elapsed:.0f}s")

    with open(args.out, "w") as f:
        json.dump({
            "args":  vars(args),
            "count": len(all_pairs),
            "pairs": all_pairs,
        }, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved → {args.out}")


if __name__ == "__main__":
    main()
