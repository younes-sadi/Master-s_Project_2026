#!/bin/bash
#
# Filename   : internlm_propA_eval_job.sh
# Description: SLURM job script for Phase II Proposition A — evaluates the
#              value-augmented InternLM2.5-StepProver on the LeanDojo Benchmark 4
#              test split (1,000 theorems).
#
# Prerequisites: internlm_propA_train_job.sh must have completed, producing
#                checkpoints/internlm_propA_v3/final/value_head.pt and adapter.
#
# Dependencies: SLURM, elan (Lean 4 toolchain), Python venv with lean_dojo, peft, transformers

#SBATCH -J propA_v2_eval
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 72:00:00
#SBATCH -o logs/internlm_propA-%j.out
#SBATCH -e logs/internlm_propA-%j.err

set -euo pipefail

cd /scratch/lustre/home/$USER/Master-s_Project/Phase_2/Proposition_A
source .venv/bin/activate

export PATH="$HOME/.elan/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/scratch/lustre/home/$USER/hf_cache
export TRANSFORMERS_CACHE=/scratch/lustre/home/$USER/hf_cache
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
# Reduces CUDA OOM risk from fragmented allocations during value head forward passes
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p logs outputs

echo "============================================================"
echo " Phase II – Proposition A: Value-Augmented Evaluation"
echo " Node     : $(hostname)"
echo " Date     : $(date)"
echo " Theorems : 1000 (LeanDojo Benchmark 4, random test split)"
echo "============================================================"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader

python internlm_value_augmented_prover.py \
  --data-path       ../ReProver/data/leandojo_benchmark_4/random \
  --split           test \
  --num-theorems    1000 \
  --timeout         240 \
  --max-steps       24 \
  --n-candidates    20 \
  --beam-size       16 \
  --max-nodes       8000 \
  --temperature     0.85 \
  --top-p           0.95 \
  --max-new-tokens  64 \
  --model-id        internlm/internlm2_5-step-prover \
  --value-ckpt-dir  checkpoints/internlm_propA_v3/final \
  --value-threshold 0.60 \
  --value-weight    2.0 \
  --out             outputs/internlm_prover_propA_test1000.json

echo "============================================================"
echo " Evaluation complete: $(date)"
echo " Results  : outputs/internlm_prover_propA_test1000.json"
echo "============================================================"
