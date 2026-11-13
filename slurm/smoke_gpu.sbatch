#!/bin/bash
# GPU smoke test on NYU Torch (T07): checks the account, the GPU and the Python environment.
# Submit from the repo root:   sbatch slurm/smoke_gpu.sbatch
# Pick a GPU type:             sbatch --constraint=a100 slurm/smoke_gpu.sbatch
# List your Slurm accounts:    my_slurm_accounts

#SBATCH --job-name=dsq-smoke
#SBATCH --account=torch_pr_CHANGE_ME
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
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
