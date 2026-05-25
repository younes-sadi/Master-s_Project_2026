# Analysis of Artificial Neural Networks for Solving Reasoning Tasks

**Author:** Belkacem Sadi  
**Supervisor:** Doc. Dr. Haroldas Giedra  
**Institution:** Vilnius University, Faculty of Mathematics and Informatics  
**Year:** 2026

---

## Overview

Master's thesis research on neural theorem proving in Lean 4. Three models are evaluated under identical conditions, a step-level error probability framework is introduced, and two architectural modifications of InternLM2.5-StepProver are proposed.

---

## Structure

```
Master's Project/
├── Phase_1/          # Comparative evaluation of 3 models (1,000 theorems each)
├── Phase_2/          # Proposition A (value head) and Proposition B (DPO refiner)
└── Results/          # Output JSON files and trained checkpoints
```

---

## Results

| Model / Configuration | Pass@1 | P(Error) |
|---|---|---|
| DeepSeek-Prover-v1.5-RL | 40.3% | 0.826 |
| ReProver | 44.6% | 0.758 |
| InternLM2.5-StepProver (baseline) | 45.7% | 0.828 |
| Proposition A — value head | **51.9%** | 0.854 |
| Proposition B — DPO refiner | 45.9% | 0.858 |

---

## Dataset

**LeanDojo Benchmark 4** — 98,734 theorems from Lean 4's Mathlib library.

- GitHub: [https://github.com/lean-dojo/LeanDojo](https://github.com/lean-dojo/LeanDojo)
- Download: [https://zenodo.org/records/8040110](https://zenodo.org/records/8040110)

Place the dataset at `ReProver/data/leandojo_benchmark_4/random/`.

---

## Models

| Model | Hugging Face |
|---|---|
| InternLM2.5-StepProver | [internlm/internlm2_5-step-prover](https://huggingface.co/internlm/internlm2_5-step-prover) |
| ReProver ByT5 | [kaiyuy/leandojo-lean4-tacgen-byt5-small](https://huggingface.co/kaiyuy/leandojo-lean4-tacgen-byt5-small) |
| DeepSeek-Prover-v1.5-RL | [deepseek-ai/DeepSeek-Prover-V1.5-RL](https://huggingface.co/deepseek-ai/DeepSeek-Prover-V1.5-RL) |

---

## Environment

- GPU: NVIDIA Tesla V100-SXM2-32GB
- Python 3.10, PyTorch 2.1.2, CUDA 12.1
- LeanDojo 1.6.0, Lean 4 toolchain 4.3.0
- Hugging Face Transformers 4.36, PEFT

---

## Running

Each subfolder in `Phase_1/` and `Phase_2/` contains a `.py` script and a `.sh` SLURM job file. Submit jobs with `sbatch`.

Phase I: all four scripts are independent — run in any order.

Phase II:
- Proposition A: training → evaluation 
- Proposition B: DPO pair collection → training → evaluation
