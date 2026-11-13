# docsearch-qlora

Document search with a quantized LoRA reranker.

## Goal

A two-stage retrieval pipeline:

1. **BM25** first-stage retrieval (Pyserini / `rank_bm25`) returns the top-k candidates.
2. A **Qwen3 reranker fine-tuned with LoRA / QLoRA** reorders those candidates.

Evaluated on **FiQA**, **SciFact** and **ACORD**, with two hard targets:

| Target | Requirement |
| --- | --- |
| Memory | Reranker inference (and QLoRA fine-tuning) fits on a single **24 GB NVIDIA L4** |
| Quality | Within **1 nDCG@10 point** of **RankLLaMA-13B** on each dataset |

## Layout

```
src/docsearch/      package: data, retrieval, reranking, training, evaluation, serving
configs/            YAML configs: datasets, models, training, benchmark
scripts/            CLIs: retrieve_bm25, evaluate, build_training_data, train, rerank, benchmark
slurm/              NYU HPC job templates (A100 training, L4 benchmarking)
tests/              unit and integration tests
docs/               architecture, experiment protocol, HPC guide, reports
notebooks/          exploration
data/ checkpoints/ results/   local artifacts (gitignored)
```

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
make install        # editable install with dev extras + pre-commit hooks
cp .env.example .env
# on the cluster: pip install -e ".[dev,gpu,pyserini]"

make data           # download FiQA, verify sha256 checksums, extract to data/raw/fiqa

python scripts/retrieve_bm25.py --dataset configs/datasets/fiqa.yaml --split train --split dev --split test
python scripts/evaluate.py --dataset configs/datasets/fiqa.yaml --run results/runs/fiqa/bm25_native_test.trec
python scripts/build_training_data.py --dataset configs/datasets/fiqa.yaml
python scripts/train.py --model configs/models/qwen3_1.7b.yaml --training configs/training/qlora.yaml
python scripts/rerank.py --dataset configs/datasets/fiqa.yaml --model configs/models/qwen3_1.7b.yaml
python scripts/evaluate.py --dataset configs/datasets/fiqa.yaml
python scripts/benchmark.py --config configs/benchmark/latency.yaml
```

## Development

```bash
make lint     # ruff check + format check
make format   # ruff format + autofix
make test     # pytest
```

## Running on NYU HPC

See [docs/hpc_guide.md](docs/hpc_guide.md). Training runs on A100 (`slurm/train_a100.sbatch`);
latency and memory benchmarks run on L4 (`slurm/bench_l4.sbatch`).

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
