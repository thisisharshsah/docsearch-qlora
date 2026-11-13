# NYU HPC guide

Check the current NYU HPC documentation for login hosts, GPU types and partition names;
they change between clusters.

## 1. Connect

Use the NYU VPN off campus, then:

```bash
ssh <netid>@<login-host>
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
pip install -e ".[dev,gpu,pyserini]"

cp .env.example .env    # add HF_TOKEN etc.
```

Point the artifact folders at scratch so they don't fill your home quota:

```bash
for d in data checkpoints results; do
  mv "$d" "$SCRATCH_ROOT/$d" && ln -s "$SCRATCH_ROOT/$d" "$d"
done
```

## 3. Submit jobs

Set `#SBATCH --account=` in both templates first.

```bash
sbatch slurm/train_a100.sbatch      # QLoRA training on one A100
sbatch slurm/bench_l4.sbatch        # latency / memory on one 24 GB L4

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
srun --account=<account> --gres=gpu:1 --cpus-per-task=4 --mem=32G --time=01:00:00 --pty bash
```

## 5. Copy results back

```bash
rsync -avz <netid>@<login-host>:/scratch/<netid>/docsearch-qlora/results/ ./results/
```
