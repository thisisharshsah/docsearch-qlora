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
scripts/            CLIs: retrieve_bm25, train, rerank, evaluate, benchmark
slurm/              NYU HPC job templates (A100 training, L4 benchmarking)
tests/              unit and integration tests
docs/               architecture, experiment protocol, HPC guide
notebooks/          exploration
data/ checkpoints/ results/   local artifacts (gitignored)
```

## Quick start

```bash
python3.11 -m venv .venv && source .venv/bin/activate
make install        # editable install with dev extras + pre-commit hooks
cp .env.example .env

python scripts/retrieve_bm25.py --dataset configs/datasets/fiqa.yaml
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
