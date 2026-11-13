#!/bin/bash
# Reranker latency / throughput / peak-memory benchmark on one 24 GB L4 (NYU HPC).
# Submit from the repo root:  sbatch slurm/bench_l4.sbatch
# Override config:            sbatch --export=ALL,BENCH_CFG=... slurm/bench_l4.sbatch
# Check `sinfo` / the NYU HPC docs for the current GPU names and partitions on your cluster.

#SBATCH --job-name=dsq-bench-l4
#SBATCH --account=torch_pr_CHANGE_ME     # list yours with: my_slurm_accounts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s               # Torch has no L4; benchmarks cap memory at 24 GB
#SBATCH --time=02:00:00
#SBATCH --exclusive                    # avoid noisy neighbours skewing latency
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

BENCH_CFG=${BENCH_CFG:-configs/benchmark/latency.yaml}

SCRATCH_ROOT=${SCRATCH_ROOT:-/scratch/$USER/docsearch-qlora}
export HF_HOME=$SCRATCH_ROOT/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
mkdir -p logs "$HF_HOME"

source "$SCRATCH_ROOT/.venv/bin/activate"
[ -f .env ] && set -a && source .env && set +a

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

python scripts/benchmark.py --config "$BENCH_CFG"

echo "Done at $(date)"
