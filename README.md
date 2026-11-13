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

# FiQA data (BEIR layout) into data/raw/fiqa
curl -L https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip -o data/fiqa.zip
unzip -q data/fiqa.zip -d data/raw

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

Every piece of work is a task on the board, done on its own branch and merged through a reviewed
pull request. The details are in [CONTRIBUTING.md](CONTRIBUTING.md); in short:

1. Claim a `Todo` task (`T01`, `T02`, …) in [TASKS.md](TASKS.md) with a board commit: your
   GitHub handle and `In Progress` in its row, pushed to `main`
   ([how to claim a task](TASKS.md#how-to-claim-a-task)).
2. Branch from `main` as `feat/`, `fix/`, `exp/` or `docs/` plus the task ID, e.g.
   `feat/T10-bm25-fiqa`, and write
   [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) ending with the task ID.
3. Open one pull request per task as a draft. When it's ready, set the task to `In Review` on the
   board; the pull request sets it to `Done`, adds a line to [CHANGELOG.md](CHANGELOG.md) and
   merges after one approving review with CI green.
4. Run cluster jobs with the templates in `slurm/` as [docs/hpc_guide.md](docs/hpc_guide.md)
   describes; every run gets a run note and a row in the
   [experiment log](docs/experiments.md).

| What | Where |
| --- | --- |
| Task board: IDs, owners, status, dependencies, due dates and acceptance criteria | [TASKS.md](TASKS.md) |
| Branches, commits, pull requests, reviews, updating TASKS.md and CHANGELOG.md, cluster jobs | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Members, roles, ownership areas and onboarding | [TEAM.md](TEAM.md) |
| Who reviews each area of `src/docsearch` | [.github/CODEOWNERS](.github/CODEOWNERS) |
| Pull request template | [.github/pull_request_template.md](.github/pull_request_template.md) |
| Issue forms: task, bug and experiment | [task.yml](.github/ISSUE_TEMPLATE/task.yml), [bug.yml](.github/ISSUE_TEMPLATE/bug.yml), [experiment.yml](.github/ISSUE_TEMPLATE/experiment.yml) |
| Changes, release by release | [CHANGELOG.md](CHANGELOG.md) |
| Experiment log: one row per run | [docs/experiments.md](docs/experiments.md) |
| How to plan and run an experiment, and the run note template | [docs/experiments/README.md](docs/experiments/README.md), [run_template.md](docs/experiments/run_template.md) |
| Decision records: the index, ADR 0001 (stack choices) and the template | [docs/decisions.md](docs/decisions.md), [0000-template.md](docs/decisions/0000-template.md) |
| Meeting notes: the template and the kickoff agenda | [docs/meetings/README.md](docs/meetings/README.md), [kickoff.md](docs/meetings/kickoff.md) |
