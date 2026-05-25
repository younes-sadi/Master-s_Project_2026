#!/bin/bash
#
# Filename   : deepseek_prover_phase1_job.sh
# Description: SLURM job script for the Phase I evaluation of DeepSeek-Prover-v1.5-RL
#              on the LeanDojo Benchmark 4 random test split (1,000 theorems).

#               Section 2.7.6 — Computing Infrastructure; Table 15]

#SBATCH -J deepseek02
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 72:00:00
#SBATCH -o logs/deepseek_prover-%j.out
#SBATCH -e logs/deepseek_prover-%j.err

set -euo pipefail

cd /scratch/lustre/home/$USER/Master-s_Project/Phase_1/DeepSeek
source .venv/bin/activate

# Make the elan-managed Lean 4 toolchain available to LeanDojo

export PATH="$HOME/.elan/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/scratch/lustre/home/$USER/hf_cache
export TRANSFORMERS_CACHE=/scratch/lustre/home/$USER/hf_cache

# Launch beam search evaluation with the thesis-specified hyperparameters.

python deepseek_prover.py \
  --data-path ../ReProver/data/leandojo_benchmark_4/random \
  --split test \
  --num-theorems 1000 \
  --timeout 180 \
  --max-steps 24 \
  --n-candidates 48 \
  --beam-size 16 \
  --max-nodes 8000 \
  --temperature 0.7 \
  --top-p 0.95 \
  --max-new-tokens 64 \
  --model-id deepseek-ai/deepseek-prover-v1.5-RL \
  --out outputs/deepseek_prover_test1000.json
