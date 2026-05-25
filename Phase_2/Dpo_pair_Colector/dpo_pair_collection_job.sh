#!/bin/bash
#
# Filename   : dpo_pair_collection_job.sh
# Description: SLURM job script for collecting real Lean 4 DPO error pairs
#              from 2,000 training theorems. Runs CPU-only via LeanDojo.
#
# Dependencies: SLURM, elan (Lean 4 toolchain), Python venv with lean_dojo

#SBATCH -J collect_dpo
#SBATCH -p gpu
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 16:00:00
#SBATCH -o logs/collect_dpo-%j.out
#SBATCH -e logs/collect_dpo-%j.err

set -euo pipefail

cd /scratch/lustre/home/$USER/Master-s_Project/ReProver
source .venv/bin/activate

# Make the elan-managed Lean 4 toolchain available to LeanDojo
export PATH="$HOME/.elan/bin:$PATH"
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/scratch/lustre/home/$USER/hf_cache

mkdir -p logs outputs

echo "[$(date)] Starting DPO pair collection on $(hostname)"

python dpo_pair_collector.py \
  --data-path             data/leandojo_benchmark_4/random \
  --split                 train \
  --num-theorems          2000 \
  --wrong-tactics-per-state 4 \
  --max-pairs-per-theorem 8 \
  --seed                  42 \
  --out                   outputs/dpo_real_pairs.json

echo "[$(date)] Collection finished."
python3 - << 'EOF'
import json
d = json.load(open("outputs/dpo_real_pairs.json"))
print(f"Total real DPO pairs collected: {d['count']}")
EOF
