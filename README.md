# docsearch-qlora

Two-stage document search for our HPML project. BM25 picks 100 candidates per query and a Qwen3
reranker fine-tuned with QLoRA puts them in order. The goal is to fit on one 24 GB NVIDIA L4 and come
within one nDCG@10 point of RankLLaMA-13B on FiQA, then SciFact and ACORD.

## Status

| Part | State |
| --- | --- |
| FiQA data, BM25, scoring, training data | Run on CPU; BM25 test nDCG@10 0.236 |
| Zero-shot reranking with Qwen3-1.7B | Run once on a Burst A100; test nDCG@10 0.177 |
| Cross-encoder (cross-encoder/ms-marco-MiniLM-L6-v2), reranking the BM25 top 100 | Run once on a Colab T4; test (648 queries) nDCG@10 0.349, MRR@10 0.422, R@100 0.539 |
| Reranking with the fine-tuned QLoRA Qwen3-1.7B | Done, nDCG@10 0.433 |
| QLoRA training (`scripts/train.py`) | Seed 42 QLoRA adapter for Qwen3-1.7B trained on a Burst A100; the 50-step smoke run (job 66162) peaked at 17.45 GB |
| Slurm templates (`slurm/`) | Run on a Burst A100: GPU test (`smoke_gpu.sbatch`, job 31651), training (`train_a100.sbatch`, smoke job 66162 and the seed 42 run) and reranking (`rerank.sbatch`, job 69475); `bench_l4.sbatch` and `rerank_cross_encoder.sbatch` not run yet |
| Benchmark (`scripts/benchmark.py`) and vLLM serving | Not written yet |

Cross-encoder timing was measured on a Colab T4, not the L4, so only its accuracy numbers are comparable.

`scripts/benchmark.py` and `src/docsearch/serving/` are placeholders and are not implemented yet,
so the L4 benchmark and vLLM serving have not been run.

## Setup

Python 3.11 with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
source .venv/bin/activate
make lint test
```

Run `uv sync --extra dev` before running the tests. Plain `uv sync` removes the dev tools, including pytest.

On the GPU nodes, install `".[gpu]"` instead, as in [docs/hpc_guide.md](docs/hpc_guide.md).

## FiQA on CPU

Download [fiqa.zip](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip)
into `data/`, then:

```bash
make data    # checks the zip against configs/datasets/fiqa.yaml and unpacks it to data/raw/fiqa
python scripts/retrieve_bm25.py --dataset configs/datasets/fiqa.yaml --split train --split dev --split test
python scripts/score_run.py --dataset configs/datasets/fiqa.yaml --split test --run results/runs/fiqa/bm25_native_test.trec
python scripts/build_training_data.py --dataset configs/datasets/fiqa.yaml
```

## Scripts

| Script | What it does |
| --- | --- |
| `retrieve_bm25.py` | Builds the BM25 index and writes the top 100 per query as a run file |
| `score_run.py` | Scores run files you already have against the qrels; it does not run a model |
| `build_training_data.py` | Writes the training groups: a query, its relevant document and 7 BM25 hard negatives |
| `rerank.py` | Runs the reranker on the BM25 candidates, writes its run file and prints its scores (GPU) |
| `train.py` | Fine-tunes the reranker with QLoRA and saves the adapter (GPU) |
| `download_data.py` | What `make data` runs |
| `benchmark.py` | Placeholder, not written yet |

## Layout

```
src/docsearch/   data, retrieval, evaluation, reranking and training code
configs/         dataset, model and training settings
scripts/         the entry points above
slurm/           Slurm job templates for Burst (only the GPU test job has run)
tests/           unit tests
docs/            HPC guide, experiment log and run notes, reports
```

## Team workflow

We commit straight to `main` with `git pull --rebase`, keep CI green, and open a pull request only
when we want a review. Details are in [CONTRIBUTING.md](CONTRIBUTING.md).

| What | Where |
| --- | --- |
| Task board: owners, status, dependencies and acceptance criteria | [TASKS.md](TASKS.md) |
| How we commit, log runs and use the cluster | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Members and ownership areas | [TEAM.md](TEAM.md) |
| Changes, release by release | [CHANGELOG.md](CHANGELOG.md) |
| Experiment log, plans and run notes | [docs/experiments.md](docs/experiments.md), [docs/experiments/README.md](docs/experiments/README.md) |
| Decision records | [docs/decisions.md](docs/decisions.md) |
| Meeting notes | [docs/meetings/README.md](docs/meetings/README.md) |
