#!/bin/bash
#
# Filename   : reprover_sequential_dojo_job.sh
# Description: SLURM job script for the sequential Dojo-based evaluation of ReProver,
#              capturing step-level metrics unavailable from the parallel DistributedProver.
#
# Dependencies: SLURM, elan (Lean 4 toolchain), Python venv with lean_dojo and transformers

#SBATCH -J reprover04
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 72:00:00
#SBATCH -o logs/reprover_seq-%j.out
#SBATCH -e logs/reprover_seq-%j.err

set -euo pipefail

cd /scratch/lustre/home/$USER/Master-s_Project/Phase_1/ReProver
source .venv/bin/activate

# Add the ReProver root to PYTHONPATH so the prover.proof_search module resolves
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/scratch/lustre/home/$USER/hf_cache
export XDG_CACHE_HOME=/scratch/lustre/home/$USER/xdg_cache

# Make the elan-managed Lean 4 toolchain available to LeanDojo
export PATH="$HOME/.elan/bin:$PATH"

mkdir -p logs outputs

echo "[$(date)] Starting ReProver model_04 (Dojo-based, step-level metrics) on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python reprover_seq.py \
  --data-path             data/leandojo_benchmark_4/random \
  --split                 test \
  --num-theorems          1000 \
  --timeout               180 \
  --max-expansions        1500 \
  --num-sampled-tactics   64 \
  --gen-ckpt-path         kaiyuy/leandojo-lean4-tacgen-byt5-small \
  --save-json             outputs/reprover_seq_test1000.json

echo "[$(date)] Done."
python3 - << 'EOF'
import json
d = json.load(open("outputs/reprover_seq_test1000.json"))
s = d["summary"]
m = s["step_level_metrics"]
print(f"Pass@1   : {s['pass_rate']:.3f}")
print(f"R_syn    : {m['R_syn']}")
print(f"R_log    : {m['R_log']}")
print(f"P(Error) : {m['P_error']}")
print(f"TDI      : {s['tdi']['entropy_bits']} bits")
EOF
