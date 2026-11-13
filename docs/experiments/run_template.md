<!--
Run note template; see README.md in this folder.
Copy it to docs/experiments/runs/<run ID>.md, with the run ID YYYY-MM-DD-<task ID>-<short name>.
Fill in the first table, Question, Setup and Command, and commit them before submitting the job;
fill in the rest when it finishes, then add the run's row to docs/experiments.md. Delete rows that don't apply.
-->

# <run ID>

| Field | Value |
| --- | --- |
| Task | T?? in TASKS.md |
| Owner | @handle |
| Status | planned, running, done or failed |
| Branch and commit | `exp/T??-<short name>` at `<short hash>` |
| Experiment issue | #<number>, if there is one |

## Question

What the run answers, and the result expected before it starts.

## Setup

| Field | Value |
| --- | --- |
| Dataset and split | e.g. FiQA test |
| Candidates | BM25 top 100 from run `<run ID>` |
| Model and method | e.g. Qwen3-1.7B, QLoRA on a 4-bit NF4 base |
| Inference engine and precision | e.g. vLLM, 4-bit weights |
| Configs | `configs/datasets/...`, `configs/models/...`, `configs/training/...` or `configs/benchmark/...` |
| Overrides | Anything passed with `--export` or on the command line |
| Seeds | e.g. 1, 2, 3 |

## Command

```bash
sbatch --export=ALL,TRAIN_CFG=configs/training/qlora.yaml slurm/train_a100.sbatch
```

## Cluster

| Field | Value |
| --- | --- |
| Slurm job IDs | |
| GPU and node | From `nvidia-smi` in the job log |
| Wall time | |
| Outputs | `results/<run ID>/` on /scratch |

## Results

| Metric | Value |
| --- | --- |
| nDCG@10 | Mean ± std over the seeds |
| Recall@100 | |
| MRR@10 | |
| Peak GPU memory (GB) | KV cache included |
| Training time (GPU-hours) | |
| Latency per query, median / p95 (ms) | |
| Documents per second | |
| Energy per query (J) | |

## Notes

What went as expected and what didn't, and any problems and how they were fixed. For a failed run,
why it failed.

## Next

Follow-up runs or tasks; add new tasks to TASKS.md.