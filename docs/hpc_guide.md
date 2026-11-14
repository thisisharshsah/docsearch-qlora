# NYU HPC guide (Burst cluster)

The course GPUs are on NYU's Burst cluster. This page only lists what we have actually run there.

| Item | Value |
| --- | --- |
| Portal | Open OnDemand, `https://ood.burst.hpc.nyu.edu` (NYU VPN) |
| Slurm account | `ece_gy_9143_b-2026fa` |
| A100 partition | `c12m85-a100-1` |
| L4 partition | `g2-standard-12` (our session there never started) |
| Storage | `/scratch/$USER` for the repo, the venv, the data and the model cache |

## 1. Start a GPU session

In Open OnDemand, start a Jupyter session with the account above, the A100 partition and 1 GPU.
Once it is running, open it and choose File > New > Terminal. Everything below runs in that terminal.

## 2. Environment

A Python 3.11 venv made with uv, with the `gpu` extra (torch, transformers, peft, bitsandbytes and
accelerate). Keep the Hugging Face cache on /scratch so the model download does not fill your home
quota.

```bash
cd /scratch/$USER/docsearch-qlora
uv venv -p 3.11 .venv
source .venv/bin/activate
uv pip install -e ".[gpu]"
export HF_HOME=/scratch/$USER/.cache/huggingface
```

## 3. Run

With the FiQA files in `data/raw/fiqa` (see the README), the zero-shot run we did was:

```bash
python scripts/retrieve_bm25.py --dataset configs/datasets/fiqa.yaml --split test
python scripts/rerank.py --dataset configs/datasets/fiqa.yaml --model configs/models/qwen3_1.7b.yaml \
    --adapter none --split test --memory-budget-gb 24
```

`--memory-budget-gb 24` caps GPU memory at the L4's 24 GB while running on an A100. The run file goes
to `results/runs/fiqa/` and the scores and timings to `results/metrics/`.

## Batch jobs

`sbatch` works from the terminal of any Jupyter session, including a CPU-only one (partition
`n2c48m24`, 0 GPUs). Submit from the repo root and create `logs/` first, since Slurm writes the job
output there:

```bash
cd /scratch/$USER/docsearch-qlora
mkdir -p logs
sbatch --partition=c12m85-a100-1 slurm/smoke_gpu.sbatch   # GPU and environment check on an A100
squeue -u $USER
cat logs/dsq-smoke-<jobid>.out
```

Run so far: `slurm/smoke_gpu.sbatch` on an A100. The other templates have not been run yet.

## Not tried yet

- The L4 partition: our L4 test job got a node, then went back to the queue and never ran.
- SSH access, Pyserini and vLLM.
