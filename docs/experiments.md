# Experiment log

One row per finished run, failed runs included, added at the bottom in the commit that logs it.
The report's tables are built from this file, so a logged number never changes: if a run turns
out wrong, strike its row through (`~~...~~`), say why in its run note, and log the corrected run
as a new row. How to plan, run and log an experiment:
[experiments/README.md](experiments/README.md).

| Column | What goes in it |
| --- | --- |
| Run ID | `YYYY-MM-DD-<task ID>-<short name>`, e.g. `2026-11-20-T14-qlora-fiqa`, linked to its note in `experiments/runs/` |
| Task | Task ID in [TASKS.md](../TASKS.md), e.g. `T14` |
| Dataset | Dataset and split, e.g. `FiQA test` |
| System | Model and method, e.g. `Qwen3-1.7B QLoRA`, `RankLLaMA-13B`, `BM25` |
| Precision | Weights at inference: `16-bit`, `8-bit` or `4-bit` |
| Seeds | How many; the metrics are the mean ± std over them |
| nDCG@10, R@100, MRR@10 | From `src/docsearch/evaluation`, on the same BM25 top 100 |
| Peak mem (GB) | Peak GPU memory, KV cache included |
| p50 / p95 (ms) | Latency per query; L4 benchmark runs only |
| Docs/s | Documents scored per second; L4 benchmark runs only |
| J/query | Energy per query; L4 benchmark runs only |
| GPU-h | Training time in GPU-hours |
| GPU | e.g. `L4 24GB`, `A100 40GB` |
| Commit | Short hash of the commit the run used |
| Job | Slurm job IDs |
| Notes | `failed` with the reason, or anything a reader needs |

Write `—` in a column that doesn't apply.

| Run ID | Task | Dataset | System | Precision | Seeds | nDCG@10 | R@100 | MRR@10 | Peak mem (GB) | p50 / p95 (ms) | Docs/s | J/query | GPU-h | GPU | Commit | Job | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [2026-11-13-T10-bm25-fiqa](experiments/runs/2026-11-13-T10-bm25-fiqa.md) | T10 | FiQA test | BM25 (native) | — | — | 0.2363 | 0.5394 | 0.2963 | — | — | — | — | — | CPU | c87d6bf | — | Matches BEIR 0.236 |
| [2026-11-13-T10-bm25-fiqa](experiments/runs/2026-11-13-T10-bm25-fiqa.md) | T10 | FiQA dev | BM25 (native) | — | — | 0.2585 | 0.5058 | 0.3129 | — | — | — | — | — | CPU | c87d6bf | — | |
| [2026-11-13-T16-zeroshot-fiqa](experiments/runs/2026-11-13-T16-zeroshot-fiqa.md) | T16 | FiQA test | Qwen3-1.7B zero-shot | 16-bit | 1 | 0.1771 | 0.5394 | 0.2139 | 5.97 | 1336 / 1507 | 76.0 | — | — | A100 40GB | e5dd5eb+fix | OOD session 30989 | Below BM25; 24 GB cap |
| [2026-12-08-T13-qlora-fiqa-smoke](experiments/runs/2026-12-08-T13-qlora-fiqa-smoke.md) | T13 | FiQA dev (20 queries) | Qwen3-1.7B QLoRA (smoke, 50 steps) | 4-bit | 1 | 0.2766 | — | — | 17.45 | — | — | — | 0.31 | A100 (24 GB cap) | 3fb0807 | 66162 | Sanity check, not a result; BM25 0.2474 on the same queries; peak mem is training |
| [2026-12-09-T17-qlora-fiqa](experiments/runs/2026-12-09-T17-qlora-fiqa.md) | T17 | FiQA test | Qwen3-1.7B QLoRA (seed42 adapter) | 16-bit | 1 | 0.4326 | 0.5394 | 0.5280 | 6.77 | 2100.8 / 2345.7 | 48.3 | — | — | A100 40GB | unknown | 69475 | Reranks the BM25 top 100 for 648 queries (64,800 pairs) in 1340.3 s; BM25 on the same queries 0.2363 / 0.5394 / 0.2963; 10.59 GB peak reserved; node b-19-60, 11:07 to 11:32 AM ET on 2026-12-09; commit is unknown because the cluster copy has no .git |
