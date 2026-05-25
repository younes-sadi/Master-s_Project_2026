#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# Filename   : reprover_distributed_prover.py
# Description: Phase I evaluation of ReProver on the LeanDojo Benchmark 4
#              (random test split, 1,000 theorems) using the DistributedProver
#              best-first search framework with retrieval-augmented tactic generation.
#
# Dependencies: lean_dojo, loguru, prover.proof_search (ReProver codebase)

import os
import json
import uuid
import hashlib
import argparse
from typing import List, Optional, Tuple
from statistics import mean

from loguru import logger

from lean_dojo import LeanGitRepo, Theorem, Pos, is_available_in_cache
import lean_dojo
from lean_dojo import constants as ld_constants

from prover.proof_search import Status, DistributedProver


def load_theorems(data_path, split, num_theorems):
    """
    Loads theorems from the benchmark split and sorts them by a deterministic
    MD5 hash of their file path and name. This ensures the same theorem ordering
    is used across all models for a fair comparison.
    """
    data_file = os.path.join(data_path, f"{split}.json")
    data = json.load(open(data_file, "r"))

    theorems, positions = [], []

    for t in data:
        repo = LeanGitRepo(t["url"], t["commit"])
        theorems.append(Theorem(repo, t["file_path"], t["full_name"]))
        positions.append(Pos(*t["start"]))

    pairs = list(zip(theorems, positions))
    pairs.sort(key=lambda x: hashlib.md5(f"{x[0].file_path}:{x[0].full_name}".encode()).hexdigest())

    theorems, positions = zip(*pairs)
    theorems, positions = list(theorems), list(positions)

    if num_theorems:
        theorems = theorems[:num_theorems]
        positions = positions[:num_theorems]

    for r in {thm.repo for thm in theorems}:
        assert is_available_in_cache(r)

    return theorems, positions


def main():
    """
    Runs the ReProver DistributedProver over the specified theorem set and
    writes a summary JSON with pass rate and runtime metrics.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--num-theorems", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--max-expansions", type=int, default=1500)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--num-gpus", type=int, default=1)
    ap.add_argument("--num-sampled-tactics", type=int, default=64)
    ap.add_argument("--gen-ckpt-path", required=True)
    ap.add_argument("--save-json", required=True)
    args = ap.parse_args()

    os.makedirs("outputs", exist_ok=True)

    logger.info(args)

    theorems, positions = load_theorems(
        args.data_path, args.split, args.num_theorems
    )

    repo_meta = json.load(open(os.path.join(args.data_path, "../metadata.json")))
    root_repo = LeanGitRepo(repo_meta["from_repo"]["url"], repo_meta["from_repo"]["commit"])

    # Initialise DistributedProver without a retriever checkpoint or reranker,
    # matching the standard ReProver single-GPU evaluation configuration.
    prover = DistributedProver(
        False,
        args.gen_ckpt_path,
        None,
        None,
        2048,
        512,
        0.0,
        None,
        None,
        args.num_workers,
        args.num_gpus,
        args.timeout,
        args.max_expansions,
        args.num_sampled_tactics,
        debug=False,
    )

    results = prover.search_unordered(root_repo, theorems, positions)

    proved = failed = discarded = 0
    rows = []

    total_time = []
    actor_time = []
    env_time = []
    nodes = []
    searched_nodes = []

    for r, thm in zip(results, theorems):
        if r is None:
            discarded += 1
            rows.append({"theorem": thm.full_name, "status": "DISCARDED"})
            continue

        if r.status == Status.PROVED:
            proved += 1
        else:
            failed += 1

        total_time.append(getattr(r, "total_time", 0))
        actor_time.append(getattr(r, "actor_time", 0))
        env_time.append(getattr(r, "environment_time", 0))
        nodes.append(getattr(r, "num_total_nodes", 0))
        searched_nodes.append(getattr(r, "num_searched_nodes", 0))

        rows.append({
            "theorem": thm.full_name,
            "status": r.status.value,
            "proof": r.proof,
        })

    # Pass rate is computed over the full requested set including discarded theorems,
    # keeping the denominator consistent with the other Phase I models.
    total_requested = args.num_theorems
    pass_rate = proved / total_requested
    failure_rate = 1 - pass_rate

    summary = {
        "proved": proved,
        "failed": failed,
        "discarded": discarded,
        "total": total_requested,
        "pass_rate": pass_rate,
        "failure_rate": failure_rate,
        "avg_total_time": mean(total_time) if total_time else 0,
        "avg_actor_time": mean(actor_time) if actor_time else 0,
        "avg_environment_time": mean(env_time) if env_time else 0,
        "avg_num_total_nodes": mean(nodes) if nodes else 0,
        "avg_num_searched_nodes": mean(searched_nodes) if searched_nodes else 0,
        # DistributedProver does not expose individual tactic outcomes,
        # so Rsyn / Rlog / P(Error) cannot be computed from this evaluation path.
        "step_level_metrics": {
            "supported": False,
            "reason": "Not exposed by DistributedProver"
        }
    }

    out = {
        "run_id": str(uuid.uuid4()),
        "summary": summary,
        "config": vars(args),
        "rows": rows
    }

    with open(args.save_json, "w") as f:
        json.dump(out, f, indent=2)

    logger.info(summary)


if __name__ == "__main__":
    main()
