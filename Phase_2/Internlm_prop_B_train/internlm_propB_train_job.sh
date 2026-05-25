#!/bin/bash
#
# Filename   : internlm_propB_train_job.sh
# Description: SLURM job script for Phase II Proposition B — DPO fine-tuning of
#              InternLM2.5-StepProver on real Lean 4 error pairs.
#
# Prerequisites: dpo_pair_collection_job.sh must have completed, producing
#                outputs/dpo_real_pairs.json
#
# Dependencies: SLURM, elan (Lean 4 toolchain), Python venv with peft and transformers

#SBATCH -J internlmPropB_train_v3
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH -t 16:00:00
#SBATCH -o logs/internlm_propB_train-%j.out
#SBATCH -e logs/internlm_propB_train-%j.err

set -euo pipefail

cd /scratch/lustre/home/$USER/Master-s_Project/Phase_2/Proposition_B
source .venv/bin/activate

export PATH="$HOME/.elan/bin:$PATH"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/scratch/lustre/home/$USER/hf_cache
export TRANSFORMERS_CACHE=/scratch/lustre/home/$USER/hf_cache
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
# Reduces CUDA OOM risk during the double forward pass required by DPO
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python -c "import peft" 2>/dev/null || pip install peft --break-system-packages --quiet

mkdir -p logs checkpoints

echo "[$(date)] Starting Phase II-B DPO training v3 on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Verify real pairs file exists before launching training
if [ ! -f "../ReProver/outputs/dpo_real_pairs.json" ]; then
    echo "ERROR: dpo_real_pairs.json not found. Run collect_dpo.sh first."
    exit 1
fi

python -c "
import json
d = json.load(open('../ReProver/outputs/dpo_real_pairs.json'))
print(f'Real DPO pairs available: {d[\"count\"]}')
"

python internlm_dpo_refiner_trainer.py \
  --data-path       ../ReProver/data/leandojo_benchmark_4/random \
  --split           train \
  --real-pairs-json ../ReProver/outputs/dpo_real_pairs.json \
  --max-examples    10000 \
  --model-id        internlm/internlm2_5-step-prover \
  --use-lora \
  --lora-rank       8 \
  --lora-alpha      16 \
  --beta            0.1 \
  --epochs          3 \
  --batch-size      1 \
  --grad-accum      16 \
  --lr              5e-5 \
  --grad-clip       1.0 \
  --warmup-ratio    0.05 \
  --max-prompt-len  640 \
  --max-tactic-len  64 \
  --seed            42 \
  --out-dir         checkpoints/internlm_propB

echo "[$(date)] Training v3 finished."
