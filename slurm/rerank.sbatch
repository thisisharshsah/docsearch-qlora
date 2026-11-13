#!/bin/bash
# Rerank BM25 candidates on NYU Torch (T16, T17, T21).
# Torch has no L4: run on an L40S (same Ada architecture) capped at the L4's 24 GB.
#
# Zero-shot FiQA test:   sbatch slurm/rerank.sbatch
# With an adapter:       sbatch --export=ALL,ADAPTER=checkpoints/qwen3_1.7b_qlora_fiqa slurm/rerank.sbatch
# 4-bit base:            sbatch --export=ALL,PRECISION=4bit slurm/rerank.sbatch
# Smoke run (5 queries): sbatch --export=ALL,LIMIT=5 --time=00:20:00 slurm/rerank.sbatch
# On an A100 instead:    sbatch --constraint=a100 --export=ALL,BUDGET_GB=0 slurm/rerank.sbatch

#SBATCH --job-name=dsq-rerank
#SBATCH --account=torch_pr_CHANGE_ME
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

DATA_CFG=${DATA_CFG:-configs/datasets/fiqa.yaml}
MODEL_CFG=${MODEL_CFG:-configs/models/qwen3_1.7b.yaml}
ADAPTER=${ADAPTER:-none}
PRECISION=${PRECISION:-bf16}
SPLIT=${SPLIT:-test}
BUDGET_GB=${BUDGET_GB:-24}
LIMIT=${LIMIT:-}

SCRATCH_ROOT=${SCRATCH_ROOT:-/scratch/$USER/docsearch-qlora}
export HF_HOME=$SCRATCH_ROOT/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
mkdir -p logs "$HF_HOME"
source "$SCRATCH_ROOT/.venv/bin/activate"
[ -f .env ] && set -a && source .env && set +a

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# Data and BM25 candidates on CPU (seconds; the index is cached)
python scripts/download_data.py --dataset "$DATA_CFG"
python scripts/retrieve_bm25.py --dataset "$DATA_CFG" --split "$SPLIT"

ARGS=(--dataset "$DATA_CFG" --model "$MODEL_CFG" --adapter "$ADAPTER"
      --precision "$PRECISION" --split "$SPLIT")
[ "$BUDGET_GB" != "0" ] && ARGS+=(--memory-budget-gb "$BUDGET_GB")
[ -n "$LIMIT" ] && ARGS+=(--limit "$LIMIT" --tag "smoke_${PRECISION}")
python scripts/rerank.py "${ARGS[@]}"

echo "Done at $(date)"
