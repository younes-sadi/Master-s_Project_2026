#!/bin/bash
#
# Filename   : internlm_propA_train_job.sh
# Description: SLURM job script for Phase II Proposition A — multi-task fine-tuning
#              of InternLM2.5-StepProver with a value head on the LeanDojo train split.
#              LoRA (rank=8) keeps peak VRAM within 32 GB; typical run is 6–10 hours.
#
# Dependencies: SLURM, elan (Lean 4 toolchain), Python venv with peft and transformers

#SBATCH -J internlmPropA_train_v3
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 72:00:00
#SBATCH -o logs/internlm_propA_train-%j.out
#SBATCH -e logs/internlm_propA_train-%j.err

set -euo pipefail

cd /scratch/lustre/home/$USER/Master-s_Project/Phase_2/Proposition_A
source .venv/bin/activate

# Make the elan-managed Lean 4 toolchain available to LeanDojo
export PATH="$HOME/.elan/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/scratch/lustre/home/$USER/hf_cache
export TRANSFORMERS_CACHE=/scratch/lustre/home/$USER/hf_cache
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
# Reduces CUDA memory fragmentation during the joint LM + value head forward passes
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Install peft if not present
python -c "import peft" 2>/dev/null || {
    echo "[setup] peft not found – installing …"
    pip install peft --break-system-packages --quiet
}



echo "[$(date)] Starting Phase II-A training job on node $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python internlm_value_head_trainer.py \
  --data-path       ../ReProver/data/leandojo_benchmark_4/random \
  --split           train \
  --model-id        internlm/internlm2_5-step-prover \
  --max-examples    100000 \
  --neg-ratio       0.50 \
  --neg-weight      3.0 \
  --trace-dir       outputs/traces_internlm_internlm2_5-step-prover_propA \
  --use-lora \
  --lora-rank       8 \
  --lora-alpha      16 \
  --epochs          3 \
  --batch-size      2 \
  --grad-accum      8 \
  --lr              2e-4 \
  --lambda-value    0.5 \
  --grad-clip       1.0 \
  --warmup-ratio    0.05 \
  --max-prompt-len  512 \
  --max-tactic-len  64 \
  --seed            42 \
  --out-dir         checkpoints/internlm_propA

echo "[$(date)] Training job finished."
