#!/bin/bash
# GPU smoke test on the NYU Burst cluster (T07): checks the account, the GPU and the Python env.
# Submit from the repo root:   sbatch slurm/smoke_gpu.sbatch
# On an A100 instead of an L4: sbatch --partition=c12m85-a100-1 slurm/smoke_gpu.sbatch

#SBATCH --job-name=dsq-smoke
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=g2-standard-12      # 1x NVIDIA L4 24 GB
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
SCRATCH_ROOT=${SCRATCH_ROOT:-/scratch/$USER/docsearch-qlora}
export HF_HOME=$SCRATCH_ROOT/.cache/huggingface
source "$SCRATCH_ROOT/.venv/bin/activate"

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python - <<'PY'
import torch, transformers, peft, bitsandbytes
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("gpu", torch.cuda.get_device_name(0))
print("transformers", transformers.__version__, "peft", peft.__version__, "bnb", bitsandbytes.__version__)
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
print("matmul ok", float((x @ x).float().abs().mean()))
PY
