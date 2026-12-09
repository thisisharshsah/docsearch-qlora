# docsearch-qlora

## Project description

Two-stage document search for our HPML project. BM25 picks 100 candidates per query and a Qwen3
reranker fine-tuned with QLoRA puts them in order. The goal is to fit on one 24 GB NVIDIA L4 and come
within one nDCG@10 point of RankLLaMA-13B on FiQA, then SciFact and ACORD.

- **Approach:** BM25 (our own implementation of the Lucene formula, k1 = 0.9, b = 0.4, on CPU)
  retrieves the top 100 documents per query. Qwen3-1.7B then scores each query and document pair
  with a yes/no prompt and ranks by the log-odds, logit(yes) - logit(no), in one forward pass per pair.
- **Training:** QLoRA. The base model is frozen in 4-bit NF4 (bitsandbytes) and only a LoRA adapter
  (PEFT) is trained, with a softmax loss over each query's relevant document and 7 BM25 hard negatives.
- **Data:** FiQA-2018 from BEIR: 57,638 documents; 5,500 train, 500 dev and 648 test queries.
- **Hardware and platform:** the target is one NVIDIA L4 (24 GB). The runs so far used an NVIDIA A100
  40 GB under Slurm on NYU Burst, because our L4 job never started.
- **Frameworks:** Hugging Face Transformers, PEFT, bitsandbytes and ir_measures.
- **Headline result:** on FiQA test (648 queries) the fine-tuned reranker reaches nDCG@10 0.433
  against 0.236 for BM25, with 1 of 3 seeds trained. See [Results](#results).

## Milestones and status

Status as of December 9, 2026. The milestones and task IDs are the ones on the board in
[TASKS.md](TASKS.md).

| Milestone | Completion | What is done and what is left |
| --- | --- | --- |
| M0. Setup: team workflow and NYU HPC (Burst) | Partly done (2 of 7 tasks Done) | Repo scaffold, CI and team workflow are done (T01, T02). T03 to T07 are still marked Todo on the board, although the A100 Slurm templates have run. |
| M1. FiQA data prep and BM25 retrieval | Complete (4 of 4) | FiQA loader, evaluation harness, BM25 top 100 and training data (T08 to T11). BM25 test nDCG@10 0.236 matches the BEIR reference. |
| M2. QLoRA training of Qwen3-1.7B on A100 | Partly done (2 of 4) | The prompt and score (T12) and QLoRA training with a passing smoke run (T13) are done. Full training (T14) is in progress: 1 of 3 seeds (seed 42) is trained. LoRA on a 16-bit base (T15) is not started. |
| M3. Reranking and evaluation on FiQA | Partly done (1 of 4) | The seed 42 adapter is evaluated on FiQA test (T17, 1 seed). The reranker (T16) is in review. The RankLLaMA-13B and monoT5-3B baselines (T18) and the significance tests (T19) are not started. A MiniLM cross-encoder baseline was also run. |
| M4. L4 latency and memory benchmark | Not started (0 of 5) | `scripts/benchmark.py` is a placeholder and nothing has run on the L4 (T20 to T24). |
| M5. Serving and demo | Not started (0 of 3) | vLLM serving, end-to-end search and the demo (T25 to T27). |
| M6. SciFact, ACORD and larger models | Not started (0 of 4) | T28 to T31. |
| M7. Final report and presentation | In progress (0 of 4 Done) | The presentation (T34) is in progress. The results scripts, the final report and the release (T32, T33, T35) are not started. |

What has run so far:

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

## Example commands

Every command in this section has been run, the GPU ones on an NVIDIA A100 on NYU Burst.

### Data, BM25 and training data (CPU)

Download [fiqa.zip](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip)
into `data/`, then:

```bash
make data    # checks the zip against configs/datasets/fiqa.yaml and unpacks it to data/raw/fiqa
python scripts/retrieve_bm25.py --dataset configs/datasets/fiqa.yaml --split train --split dev --split test
python scripts/score_run.py --dataset configs/datasets/fiqa.yaml --split test --run results/runs/fiqa/bm25_native_test.trec
python scripts/build_training_data.py --dataset configs/datasets/fiqa.yaml
```

### Cluster environment (NYU Burst)

From [docs/hpc_guide.md](docs/hpc_guide.md), in the copy of the repo on `/scratch`:

```bash
cd /scratch/$USER/docsearch-qlora
uv venv -p 3.11 .venv
source .venv/bin/activate
uv pip install -e ".[gpu]"
export HF_HOME=/scratch/$USER/.cache/huggingface
mkdir -p logs
```

### Slurm jobs (A100 partition `c12m85-a100-1`)

```bash
# GPU and environment check (job 31651)
sbatch --partition=c12m85-a100-1 slurm/smoke_gpu.sbatch
# 50-step QLoRA smoke run (job 66162)
sbatch --export=ALL,SMOKE=1 slurm/train_a100.sbatch
# Full QLoRA training, seed 42
sbatch --export=ALL,SEED=42 slurm/train_a100.sbatch
# Rerank FiQA test with the seed 42 adapter (job 69475)
sbatch --partition=c12m85-a100-1 --export=ALL,ADAPTER=checkpoints/qwen3_1.7b_qlora_fiqa/seed42 slurm/rerank.sbatch

squeue -u $USER
cat logs/dsq-rerank-<jobid>.out
```

### Training and reranking (GPU)

The training job calls `scripts/train.py` and the reranking job calls `scripts/rerank.py`:

```bash
# QLoRA training, seed 42 (the smoke run used --smoke and no --seed)
python scripts/train.py --model configs/models/qwen3_1.7b.yaml --training configs/training/qlora.yaml \
    --dataset configs/datasets/fiqa.yaml --seed 42

# Zero-shot reranking of the BM25 top 100, capped at the L4's 24 GB
python scripts/rerank.py --dataset configs/datasets/fiqa.yaml --model configs/models/qwen3_1.7b.yaml \
    --adapter none --split test --memory-budget-gb 24

# Reranking with the seed 42 QLoRA adapter (job 69475)
python scripts/rerank.py --dataset configs/datasets/fiqa.yaml --model configs/models/qwen3_1.7b.yaml \
    --adapter checkpoints/qwen3_1.7b_qlora_fiqa/seed42 --precision bf16 --split test
```

`scripts/train.py` saves the adapter and `run_info.json` under
`checkpoints/qwen3_1.7b_qlora_fiqa/seed42/`. `scripts/rerank.py` writes its run file to
`results/runs/fiqa/` and its scores and timings to `results/metrics/`.

The cross-encoder baseline ran on a Colab T4 from `notebooks/rerank_cross_encoder_colab.ipynb`.

Not run yet: `slurm/bench_l4.sbatch`, `slurm/rerank_cross_encoder.sbatch` and anything on the L4
partition (`g2-standard-12`), where our job never started.

## Results

FiQA test, 648 queries. Every reranker reorders the same BM25 top 100 (64,800 pairs), and every
system is scored by the same code (`src/docsearch/evaluation`). The numbers come from
`results/metrics/*.json` and [docs/experiments.md](docs/experiments.md).

| System | Weights | nDCG@10 | R@100 | MRR@10 | Peak GPU memory (GB) | Latency per query, median / p95 (ms) | Docs/s | GPU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BM25 (native) | n/a | 0.2363 | 0.5394 | 0.2963 | n/a | n/a | n/a | CPU |
| Qwen3-1.7B zero-shot | 16-bit | 0.1771 | 0.5394 | 0.2139 | 5.97 | 1336 / 1507 | 76.0 | A100 40 GB, capped at 24 GB |
| Cross-encoder (ms-marco-MiniLM-L6-v2) | n/a | 0.3487 | 0.5394 | 0.4222 | 0.62 | 545 / 665 | 180.6 | Colab T4 |
| **Qwen3-1.7B QLoRA, seed 42 adapter** | 16-bit | **0.4326** | 0.5394 | **0.5280** | 6.77 | 2101 / 2346 | 48.3 | A100 40 GB (job 69475) |

Reranking ceiling on FiQA test, with every relevant document in the BM25 candidates moved to the top:

| Candidates | nDCG@10 |
| --- | --- |
| Top 20 | 0.4146 |
| Top 100 | 0.5888 |

Training cost, from the 50-step QLoRA smoke run (job 66162, 1,600 training groups, A100 capped at 24 GB):

| Measure | Value |
| --- | --- |
| Training time | 1,098 s (0.31 GPU-hours, about 22 s per step) |
| Peak GPU memory, training | 17.45 GB |
| Training loss | 1.835 falling to 1.041 |

The time and peak memory of the full seed 42 run (443 steps) are not in the experiment log yet.

### Observations

- **Fine-tuning works.** The QLoRA adapter lifts nDCG@10 from 0.2363 (BM25) to 0.4326, 19.6 points
  higher, and MRR@10 from 0.2963 to 0.5280. It is also 8.4 points above the MiniLM cross-encoder (0.3487).
- **Zero-shot does not.** Without fine-tuning the same Qwen3-1.7B scores 0.1771, 5.9 points below
  BM25, so in-domain tuning is required.
- **Recall@100 is the same for every system (0.5394)** because reranking only reorders the same
  BM25 top 100.
- **There is a ceiling.** BM25 puts only 54% of the relevant documents in its top 100, so no
  reranker on these candidates can pass 0.5888 nDCG@10. QLoRA is 56% of the way from BM25 to that
  ceiling, and already above the 0.4146 ceiling of the top 20.
- **Memory fits, speed is the bottleneck.** Reranking peaked at 6.77 GB (10.59 GB reserved) and
  smoke-run training at 17.45 GB, both under the 24 GB budget. The fine-tuned run takes about 2.1 s
  per query of 100 documents on an A100 (48.3 docs/s, against 76.0 zero-shot at the same precision).

Limitations:

- Only 1 of 3 seeds (seed 42) is trained, so the QLoRA numbers are single values, not a mean ± std.
- Nothing has run on the L4 yet. Timings are from an A100 and, for the cross-encoder, a Colab T4, so
  only the accuracy numbers compare across systems.
- RankLLaMA-13B has not been run, so the goal of coming within one nDCG@10 point of it is untested.
- The metrics file for job 69475 records its commit as `unknown`, because the cluster copy has no `.git`.

## Repository and code structure

The package is in `src/docsearch/`, the command-line entry points are in `scripts/`, and the Slurm
jobs that call them are in `slurm/`.

### Scripts

| Script | What it does |
| --- | --- |
| `retrieve_bm25.py` | Builds the BM25 index and writes the top 100 per query as a run file |
| `score_run.py` | Scores run files you already have against the qrels; it does not run a model |
| `build_training_data.py` | Writes the training groups: a query, its relevant document and 7 BM25 hard negatives |
| `rerank.py` | Runs the reranker on the BM25 candidates, writes its run file and prints its scores (GPU) |
| `train.py` | Fine-tunes the reranker with QLoRA and saves the adapter (GPU) |
| `rerank_cross_encoder.py` | Reranks the BM25 candidates with the MiniLM cross-encoder baseline |
| `download_data.py` | What `make data` runs |
| `benchmark.py` | Placeholder, not written yet |

### Layout

```
src/docsearch/
  data/            FiQA BEIR loader, checked download, training groups
  retrieval/       BM25 (Lucene formula), text analyzer, TREC run files
  reranking/       yes/no prompt and score, Qwen3 reranker, cross-encoder baseline
  training/        training data, group softmax loss, QLoRA trainer
  evaluation/      nDCG@10, Recall@100 and MRR@10 with ir_measures
  serving/         placeholder, not implemented yet
configs/           dataset, model, training and benchmark settings (YAML)
scripts/           the entry points above
slurm/             Slurm job templates for NYU Burst
notebooks/         Colab notebook for the cross-encoder baseline
tests/             unit tests and a tiny BEIR fixture
results/metrics/   scores and timings of every run (JSON)
logs/              Slurm output of the GPU test job
docs/              HPC guide, architecture, experiment log and run notes, decisions, reports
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
