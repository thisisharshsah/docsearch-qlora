#!/bin/bash
# Rerank BM25 candidates with a generic cross-encoder baseline on one NVIDIA L4
# (NYU Burst cluster, partition g2-standard-12). Useful as a third-party point of comparison.
#
# Default (MS MARCO MiniLM-L6-v2, FiQA test):
#   sbatch slurm/rerank_cross_encoder.sbatch
# Smoke run (5 queries):
#   sbatch --export=ALL,LIMIT=5 --time=00:20:00 slurm/rerank_cross_encoder.sbatch
# Different model:
#   sbatch --export=ALL,MODEL_ID=BAAI/bge-reranker-base,TAG=ce_bge_reranker_base slurm/rerank_cross_encoder.sbatch
# On an A100 instead:
#   sbatch --partition=c12m85-a100-1 slurm/rerank_cross_encoder.sbatch
#
# Requires sentence-transformers in the venv (pip install -e ".[baselines]").

#SBATCH --job-name=dsq-ce-rerank
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=g2-standard-12      # 1x NVIDIA L4 24 GB
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

DATA_CFG=${DATA_CFG:-configs/datasets/fiqa.yaml}
MODEL_ID=${MODEL_ID:-cross-encoder/ms-marco-MiniLM-L6-v2}
SPLIT=${SPLIT:-test}
BATCH_SIZE=${BATCH_SIZE:-32}
MAX_LENGTH=${MAX_LENGTH:-512}
LIMIT=${LIMIT:-}
TAG=${TAG:-}
DEVICE=${DEVICE:-}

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

ARGS=(--dataset "$DATA_CFG" --model "$MODEL_ID" --split "$SPLIT"
      --batch-size "$BATCH_SIZE" --max-length "$MAX_LENGTH")
[ -n "$LIMIT" ] && ARGS+=(--limit "$LIMIT")
[ -n "$TAG" ] && ARGS+=(--tag "$TAG")
[ -n "$DEVICE" ] && ARGS+=(--device "$DEVICE")
python scripts/rerank_cross_encoder.py "${ARGS[@]}"

echo "Done at $(date)"
