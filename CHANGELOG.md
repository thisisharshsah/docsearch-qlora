# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Every notable change adds a
line under Unreleased; a release moves those lines under a new version heading.

## [Unreleased]

### Added

- Fine-tuned reranker result on FiQA test: Qwen3-1.7B with the seed42 QLoRA adapter, reranking the BM25 top 100 on 648 queries, reaches nDCG@10 0.433 (BM25 0.236), MRR@10 0.528 (BM25 0.296) and R@100 0.539, 1 seed, Burst A100 job 69475 (T17).
- QLoRA / LoRA training of the reranker (`docsearch.training`, `scripts/train.py`): softmax loss over
  each query's positive and BM25 hard negatives; saves the adapter and `run_info.json` (loss curve,
  time, peak memory, dev metrics); `--smoke` runs 50 steps. `slurm/train_a100.sbatch` takes `SMOKE`
  and `SEED` and builds the training data on first use. A100 smoke run passed on Burst (job 66162:
  50 steps, loss 1.84 to 1.04, adapter saved, dev nDCG@10 0.277 on 20 queries) (T13).
- Yes/no relevance prompt and P(yes) score (`docsearch.reranking.prompt`) and a batched reranker
  with bf16/8-bit/4-bit bases, optional LoRA adapter, per-query latency and peak GPU memory;
  `scripts/rerank.py` writes the run, metrics and timings (T12, T16).
- Slurm jobs for the NYU Burst cluster: `slurm/smoke_gpu.sbatch` and `slurm/rerank.sbatch` on an
  L4 (`g2-standard-12`); `--memory-budget-gb` keeps the 24 GB budget when running on an A100 (T07).
- `make data` / `scripts/download_data.py`: idempotent FiQA download with sha256 checks of the zip and every extracted file; datasets stay out of git (T08).
- Midpoint checkpoint report (`docs/reports/midpoint/`): source script, Word file and PDF.
- FiQA BEIR loader (`docsearch.data`), evaluation harness on `ir_measures` (nDCG@10, R@100,
  MRR@10), BM25 retrieval with a NumPy/SciPy Lucene-formula backend and a Pyserini backend, TREC
  run files, and BM25 hard-negative training groups (`scripts/build_training_data.py`); FiQA test
  BM25 nDCG@10 0.236, matching BEIR (T08, T09, T10, T11).

- Team workflow: task board (`TASKS.md`), contributing guide, pull request template, task, bug and
  experiment issue forms, `CODEOWNERS`, team page (`TEAM.md`), experiment log
  (`docs/experiments.md`), decision records (`docs/decisions.md`, ADR 0001: stack choices) and
  meeting notes (`docs/meetings/`) (T02).
- "How to claim a task" section in `TASKS.md`, and a guide to updating `TASKS.md` and
  `CHANGELOG.md` in `CONTRIBUTING.md` (T02).

### Fixed

- Reranker ranks by log-odds of yes instead of P(yes), which saturated to 0/1 in float32 and tied scores (T16).

### Changed

- README completed for the final submission: project description, "Milestones and status", example commands for every step run so far (CPU, training, reranking and the sbatch jobs), a "Results" section with a results table and observations, and the code structure.
- `scripts/evaluate.py` is now `scripts/score_run.py`: it only scores run files that already exist.
- vLLM moved from the `gpu` extra to a new `serving` extra; `accelerate` added to `gpu`.
- README and HPC guide cut down to steps we have actually run; the rest is listed as not tried.
- Workflow: commit straight to `main` with `git pull --rebase`; pull requests only when a review
  is wanted. `CONTRIBUTING.md`, the `TASKS.md` header and the README's team section cut down to
  match.
- The `gpu` extra needs `transformers>=5.0`; adapters are saved per seed, so the default adapter
  path is `checkpoints/qwen3_1.7b_qlora_fiqa/seed42` (T13).
- Slurm templates use the course account and Burst partitions (`g2-standard-12` L4, `c12m85-a100-1` A100); `docs/hpc_guide.md` rewritten for the Burst cluster (T07).
- Core dependencies are now CPU-only; torch, transformers, peft, bitsandbytes and vllm moved to the
  `gpu` extra and Pyserini to the `pyserini` extra; CI installs `.[dev]` (T08).
- Task IDs are now `T01`–`T35` instead of `M0-1` style, and statuses are `Todo`, `In Progress`,
  `In Review` and `Done`; branches are named like `feat/T10-bm25-fiqa` (T02).
- `TEAM.md` moved to the repo root and the pull request template to
  `.github/pull_request_template.md` (T02).
- Project scaffold: `docsearch` package (data, retrieval, reranking, training, evaluation,
  serving), YAML configs, CLI scripts, NYU HPC Slurm templates for A100 training and L4
  benchmarks, and CI running ruff and pytest.