#!/bin/bash
# Train the Qwen3 reranker with QLoRA on one A100 (NYU Burst cluster) (T13, T14).
#
# Smoke run (50 steps):  sbatch --export=ALL,SMOKE=1 slurm/train_a100.sbatch
# Full run for a seed:   sbatch --export=ALL,SEED=42 slurm/train_a100.sbatch
# Other configs:         sbatch --export=ALL,TRAIN_CFG=...,MODEL_CFG=...,DATA_CFG=... slurm/train_a100.sbatch
# Output: checkpoints/<run>/seed<N>/ (or smoke/) with the adapter and run_info.json

#SBATCH --job-name=dsq-train
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=c12m85-a100-1       # 1x NVIDIA A100
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=NETID@nyu.edu

set -euo pipefail

MODEL_CFG=${MODEL_CFG:-configs/models/qwen3_1.7b.yaml}
TRAIN_CFG=${TRAIN_CFG:-configs/training/qlora.yaml}
DATA_CFG=${DATA_CFG:-configs/datasets/fiqa.yaml}
SEED=${SEED:-}            # empty: the training config's seed
SMOKE=${SMOKE:-0}

SCRATCH_ROOT=${SCRATCH_ROOT:-/scratch/$USER/docsearch-qlora}
export HF_HOME=$SCRATCH_ROOT/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
mkdir -p logs "$HF_HOME"
source "$SCRATCH_ROOT/.venv/bin/activate"
[ -f .env ] && set -a && source .env && set +a

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# First run only: FiQA, BM25 train and dev candidates, training groups (CPU, a few minutes)
if [ ! -f data/processed/fiqa/train_groups.jsonl ]; then
    python scripts/download_data.py --dataset "$DATA_CFG"
    python scripts/retrieve_bm25.py --dataset "$DATA_CFG" --split train --split dev
    python scripts/build_training_data.py --dataset "$DATA_CFG" --training "$TRAIN_CFG"
fi

ARGS=(--model "$MODEL_CFG" --training "$TRAIN_CFG" --dataset "$DATA_CFG")
[ -n "$SEED" ] && ARGS+=(--seed "$SEED")
[ "$SMOKE" = "1" ] && ARGS+=(--smoke)
python scripts/train.py "${ARGS[@]}"

echo "Done at $(date)"
