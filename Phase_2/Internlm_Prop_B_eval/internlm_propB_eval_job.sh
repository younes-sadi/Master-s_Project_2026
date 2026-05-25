#!/bin/bash
#
# Filename   : internlm_propB_eval_job.sh
# Description: SLURM job script for Phase II Proposition B — evaluates the
#              error-conditioned refiner on the LeanDojo Benchmark 4 test split
#              (1,000 theorems) using the DPO checkpoint from internlm_propB_train_job.sh.
#
# Dependencies: SLURM, elan (Lean 4 toolchain), Python venv with peft and transformers

#SBATCH -J internlmPropB_eval_v2
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 72:00:00
#SBATCH -o logs/internlm_propB-%j.out
#SBATCH -e logs/internlm_propB-%j.err

set -euo pipefail

cd /scratch/lustre/home/$USER/Master-s_Project/Phase_2/Proposition_B
source .venv/bin/activate

export PATH="$HOME/.elan/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/scratch/lustre/home/$USER/hf_cache
export TRANSFORMERS_CACHE=/scratch/lustre/home/$USER/hf_cache
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
# Reduces CUDA OOM risk from the extra refiner forward pass per semantic error
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs outputs

echo "[$(date)] Starting Phase II-B evaluation v2 on node $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python internlm_error_conditioned_prover.py \
  --data-path           ../ReProver/data/leandojo_benchmark_4/random \
  --split               test \
  --num-theorems        1000 \
  --timeout             240 \
  --max-steps           24 \
  --n-candidates        20 \
  --beam-size           16 \
  --max-nodes           8000 \
  --temperature         0.7 \
  --top-p               0.95 \
  --max-new-tokens      64 \
  --max-refine-per-step 2 \
  --model-id            internlm/internlm2_5-step-prover \
  --refiner-ckpt        checkpoints/internlm_propB/final \
  --out                 outputs/internlm_prover_propB_test1000.json

echo "[$(date)] Evaluation v2 finished."
