# 2026-12-08-T13-qlora-fiqa-smoke

| Field | Value |
| --- | --- |
| Task | T13 (QLoRA training, smoke run) in TASKS.md |
| Owner | `@thisisharshsah` |
| Status | done |
| Commit | `3fb0807` on `main` (`run_info.json` says `unknown` because the Burst copy has no `.git`) |

## Question

Does QLoRA training of Qwen3-1.7B on FiQA run end to end on one A100 within the 24 GB budget?
Expected: the loss falls, peak memory stays under 24 GB, the adapter is saved, and the adapter
can rerank dev queries.

## Setup

| Field | Value |
| --- | --- |
| Dataset and split | FiQA train, 1,600 training groups (smoke subset); FiQA dev, 20 queries, for the check |
| Candidates | BM25 hard negatives for training; BM25 top 100 for the dev check |
| Model and method | `Qwen/Qwen3-1.7B`, QLoRA: 4-bit NF4 base, LoRA adapter |
| Inference engine and precision | Transformers, 4-bit NF4 base with the LoRA adapter |
| Memory cap | 24 GB (the L4 budget) |
| Configs | `configs/datasets/fiqa.yaml`, `configs/models/qwen3_1.7b.yaml`, `configs/training/qlora.yaml` |
| Overrides | `SMOKE=1` (passes `--smoke` to `scripts/train.py`: 50 steps) |
| Seeds | 1 (the training config's default; `SEED` not set) |

## Command

```bash
cd /scratch/hs6259/docsearch-qlora
sbatch --export=ALL,SMOKE=1 slurm/train_a100.sbatch
```

## Cluster

| Field | Value |
| --- | --- |
| Cluster | NYU Burst, account `ece_gy_9143_b-2026fa`, partition `c12m85-a100-1` |
| Slurm job IDs | 66162 |
| GPU | NVIDIA A100, capped at 24 GB |
| Wall time | About 21 min; training 1,098 s (about 22 s/step) |
| Log | `logs/dsq-train-66162.out` |
| Outputs | Adapter and `run_info.json` in `/scratch/hs6259/docsearch-qlora/checkpoints/qwen3_1.7b_qlora_fiqa/smoke` on Burst (not in git) |

## Results

| Metric | QLoRA smoke (4-bit + adapter) | BM25 (same 20 queries) |
| --- | --- | --- |
| nDCG@10, FiQA dev (20 queries) | 0.2766 | 0.2474 |
| Peak GPU memory, training (GB) | 17.45 | — |
| Training time (GPU-hours) | 0.31 (1,098 s) | — |
| Latency per query, median / p95 (ms), 100 candidates | 2230 / 2680 | — |
| Documents per second | 45.3 | — |

Training loss, 50 steps:

| Epoch | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 | Mean |
| --- | --- | --- | --- | --- | --- | --- |
| Loss | 1.835 | 1.217 | 1.141 | 1.031 | 1.041 | 1.253 |

## Notes

- The smoke run passed: all 50 steps finished, the loss fell from 1.835 to 1.041, and the adapter
  and `run_info.json` were saved.
- Dev nDCG@10 is a sanity check, not a result: 20 queries and 50 steps are too few to compare
  systems.
- Peak training memory was 17.45 GB, under the 24 GB cap.
- Reranking with the 4-bit base and adapter ran at 45.3 docs/s, slower than zero-shot bf16 at
  76.0 docs/s (T16). 4-bit trades throughput for memory.
- Latency and docs/s were measured on an A100, not the L4, so they stay out of the L4-only columns
  in `docs/experiments.md`.
- `run_info.json` records `commit: unknown` because the Burst copy was unpacked from
  `git archive` and has no `.git`; the code is `3fb0807`.

## Next

- Full run: `sbatch --export=ALL,SEED=42 slurm/train_a100.sbatch` (443 steps, about 3 h), then
  rerank FiQA test with the seed 42 adapter and compare with BM25 0.2363 and zero-shot 0.1771.