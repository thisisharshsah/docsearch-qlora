#!/bin/bash
# QLoRA reranker training on one A100 (NYU HPC).
# Submit from the repo root:  sbatch slurm/train_a100.sbatch
# Override configs:           sbatch --export=ALL,MODEL_CFG=...,TRAIN_CFG=...,DATA_CFG=... slurm/train_a100.sbatch
# Check `sinfo` / the NYU HPC docs for the current GPU names and partitions on your cluster.

#SBATCH --job-name=dsq-train
#SBATCH --account=torch_pr_CHANGE_ME     # list yours with: my_slurm_accounts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=NETID@nyu.edu

set -euo pipefail

MODEL_CFG=${MODEL_CFG:-configs/models/qwen3_1.7b.yaml}
TRAIN_CFG=${TRAIN_CFG:-configs/training/qlora.yaml}
DATA_CFG=${DATA_CFG:-configs/datasets/fiqa.yaml}

SCRATCH_ROOT=${SCRATCH_ROOT:-/scratch/$USER/docsearch-qlora}
export HF_HOME=$SCRATCH_ROOT/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
mkdir -p logs "$HF_HOME"

# Environment: a venv (or conda env) kept on /scratch, created once per the HPC guide.
source "$SCRATCH_ROOT/.venv/bin/activate"
[ -f .env ] && set -a && source .env && set +a

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi

python scripts/train.py \
    --model "$MODEL_CFG" \
    --training "$TRAIN_CFG" \
    --dataset "$DATA_CFG"

echo "Done at $(date)"
