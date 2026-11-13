# NYU HPC guide (Burst cluster)

The course runs on NYU's Burst cluster (Google Cloud nodes behind NYU HPC), not on Torch's own
GPUs. Burst and Torch have separate file systems.

| Item | Value |
| --- | --- |
| Web portal | Open OnDemand at `https://ood.burst.hpc.nyu.edu` (NYU VPN): Jupyter and Code Server sessions with a terminal |
| SSH | `ssh <netid>@login.torch.hpc.nyu.edu`, then `ssh burst` (or `ProxyJump` in `~/.ssh/config`) |
| Slurm account | `ece_gy_9143_b-2026fa` |
| L4 (24 GB) | partition `g2-standard-12`, `--gres=gpu:1` |
| A100 | partition `c12m85-a100-1`, `--gres=gpu:1` (fallback when the L4 queue is long) |
| Storage | `/scratch/$USER` for envs, caches, data and results; `$HOME` for code |

**L4 target.** Benchmarks run on a real L4 (`g2-standard-12`). If only A100s are free, pass
`--memory-budget-gb 24` (or `BUDGET_GB=24` to `slurm/rerank.sbatch`) so the 24 GB budget still
holds; latency on an A100 is then reported as A100 latency.

## 1. Connect

Easiest: open a JupyterLab session in Open OnDemand (account `ece_gy_9143_b-2026fa`, partition
`g2-standard-12`, 1 GPU) and use File > New > Terminal. Over SSH:

```bash
ssh <netid>@login.torch.hpc.nyu.edu
ssh burst
```

## 2. One-time setup

Keep code in `$HOME` (small, backed up) and environments, caches and data in `/scratch`
(large, not backed up, purged when unused).

```bash
git clone <repo-url> ~/docsearch-qlora
cd ~/docsearch-qlora

export SCRATCH_ROOT=/scratch/$USER/docsearch-qlora
mkdir -p "$SCRATCH_ROOT"
python3.11 -m venv "$SCRATCH_ROOT/.venv"     # or a conda env / Singularity overlay
source "$SCRATCH_ROOT/.venv/bin/activate"
pip install -e ".[dev,gpu]"     # add ,pyserini only if Java 21 is available
make data                          # FiQA into data/raw (verified)

cp .env.example .env    # add HF_TOKEN etc.
```

Point the artifact folders at scratch so they don't fill your home quota:

```bash
for d in data checkpoints results; do
  mv "$d" "$SCRATCH_ROOT/$d" && ln -s "$SCRATCH_ROOT/$d" "$d"
done
```

## 3. Submit jobs

The templates in `slurm/` already use the course account `ece_gy_9143_b-2026fa`.

```bash
sbatch slurm/smoke_gpu.sbatch                         # T07: GPU, account and env check
sbatch --export=ALL,LIMIT=5 slurm/rerank.sbatch       # 5-query reranking smoke run
sbatch slurm/rerank.sbatch                            # zero-shot Qwen3-1.7B on FiQA test, one L4
sbatch --export=ALL,SMOKE=1 slurm/train_a100.sbatch   # 50-step QLoRA smoke run on one A100
sbatch --export=ALL,SEED=42 slurm/train_a100.sbatch   # full QLoRA run for one seed
sbatch slurm/bench_l4.sbatch                          # latency / memory on one L4

squeue -u $USER                     # queue status
tail -f logs/dsq-train-<jobid>.out  # follow a job's log
scancel <jobid>                     # cancel
```

Override configs without editing the template:

```bash
sbatch --export=ALL,TRAIN_CFG=configs/training/qlora.yaml slurm/train_a100.sbatch
```

## 4. Interactive debugging

```bash
srun --account=ece_gy_9143_b-2026fa --partition=g2-standard-12 --gres=gpu:1 --cpus-per-task=4 --mem=32G \
     --time=01:00:00 --pty bash
```

## 5. Copy results back

```bash
rsync -avz burst:/scratch/<netid>/docsearch-qlora/results/ ./results/
```
