# NYU HPC guide (Torch)

Facts below are from the NYU RTS docs (services.rt.nyu.edu/docs/hpc); check them if a step fails.

| Item | Value |
| --- | --- |
| Login | `ssh <netid>@login.torch.hpc.nyu.edu` (NYU VPN off campus; Microsoft device-login 2FA) |
| Web portal | Open OnDemand at `https://ood.torch.hpc.nyu.edu` (VPN), shell under Clusters |
| Slurm account | `torch_pr_<...>` from an allocation at projects.hpc.nyu.edu; list yours with `my_slurm_accounts` |
| GPUs | H200, L40S, B200, RTX Pro 6000, H100, A100; **no L4** |
| GPU request | `--gres=gpu:1 --constraint=<type>` (e.g. `l40s`, `a100`); don't name partitions |

**L4 target on Torch.** The proposal's 24 GB L4 is emulated on an L40S (same Ada Lovelace
architecture, 48 GB) with `--memory-budget-gb 24`, which caps the process at 24 GB so anything
that wouldn't fit an L4 fails the same way. Memory results transfer directly; latency on the
L40S is faster than a real L4 (more bandwidth and compute), so latency numbers are reported as
L40S numbers.

## 1. Connect

```bash
ssh <netid>@login.torch.hpc.nyu.edu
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

Set `#SBATCH --account=` in every template in `slurm/` first (`my_slurm_accounts`).

```bash
sbatch slurm/smoke_gpu.sbatch                         # T07: GPU, account and env check
sbatch --export=ALL,LIMIT=5 slurm/rerank.sbatch       # 5-query reranking smoke run
sbatch slurm/rerank.sbatch                            # zero-shot Qwen3-1.7B on FiQA test, 24 GB cap
sbatch slurm/train_a100.sbatch                        # QLoRA training on one A100
sbatch slurm/bench_l4.sbatch                          # latency / memory, L40S capped at 24 GB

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
srun --account=torch_pr_<...> --gres=gpu:1 --constraint=l40s --cpus-per-task=4 --mem=32G \
     --time=01:00:00 --pty bash
```

## 5. Copy results back

```bash
rsync -avz <netid>@login.torch.hpc.nyu.edu:/scratch/<netid>/docsearch-qlora/results/ ./results/
```
