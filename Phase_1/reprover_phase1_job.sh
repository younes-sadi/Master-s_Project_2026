#!/bin/bash
#
# Filename   : reprover_phase1_job.sh
# Description: SLURM job script for the Phase I evaluation of ReProver on the
#              LeanDojo Benchmark 4 random test split (1,000 theorems).
#
# Dependencies: SLURM, elan (Lean 4 toolchain), Python venv with lean_dojo and ReProver

#SBATCH -J reprover03
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 72:00:00
#SBATCH -o logs/reprover-%j.out
#SBATCH -e logs/reprover-%j.err

set -euo pipefail

cd /scratch/lustre/home/$USER/Master-s_Project/Phase_1/ReProver

source .venv/bin/activate


export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

export HF_HOME=/scratch/lustre/home/$USER/hf_cache
export XDG_CACHE_HOME=/scratch/lustre/home/$USER/xdg_cache

# Make the elan-managed Lean 4 toolchain available to LeanDojo
export PATH="$HOME/.elan/bin:$PATH"

python reprover_distributed_prover.py \
  --data-path data/leandojo_benchmark_4/random \
  --split test \
  --num-theorems 1000 \
  --timeout 180 \
  --max-expansions 1500 \
  --num-workers 1 \
  --num-gpus 1 \
  --num-sampled-tactics 64 \
  --gen-ckpt-path kaiyuy/leandojo-lean4-tacgen-byt5-small \
  --save-json outputs/reprover_test1000.json
