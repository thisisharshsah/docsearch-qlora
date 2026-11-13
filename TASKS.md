# Task board

The team's shared board. Every piece of work is a row here. Members and the areas they own are in
[TEAM.md](TEAM.md); branches, commits, pull requests and reviews are in
[CONTRIBUTING.md](CONTRIBUTING.md).

| Column | Meaning |
| --- | --- |
| ID | Stable task ID (`T01`, `T02`, …) used in branch names, commits and PR titles; never renumbered or reused |
| Owner | GitHub handle of whoever claimed the task; `Unassigned` until then |
| Status | `Todo`, `In Progress`, `In Review` or `Done` (see below) |
| Depends on | Tasks that must be `Done` before this one starts |
| Due | `TBD`: the proposal (*Document Search with Quantized LoRA*) gives no dates; set them at the kickoff from the course schedule (T04) |
| Acceptance criteria | What must hold before the pull request that finishes the task is merged |

## Statuses

| Status | Meaning | Set by |
| --- | --- | --- |
| `Todo` | Nobody has claimed it | Whoever adds the row |
| `In Progress` | Claimed; the owner is working on a branch | The owner, with a board commit |
| `In Review` | Its pull request is ready and waiting for review | The owner, with a board commit |
| `Done` | Its pull request is merged | The task's own pull request |

## How to claim a task

1. **Pick** a `Todo` task whose *Depends on* tasks are all `Done`.
2. **Claim it** with a board commit (a commit to `main` that changes only this file): put your
   GitHub handle in Owner and `In Progress` in Status, with the message `docs(tasks): claim T10`.
   The first claim to reach `main` wins; if someone beat you to it, pick another task.
3. **Branch** from the updated `main` as `feat/T10-bm25-fiqa` (other prefixes in
   [CONTRIBUTING.md](CONTRIBUTING.md#branches)) and open a draft pull request early.
4. **Ask for review**: a board commit sets Status to `In Review`; on your branch, set the row to
   `Done` and add a line to [CHANGELOG.md](CHANGELOG.md), then mark the pull request ready.
5. **Merge** after one approval with CI green (*Squash and merge*). The row on `main` now reads
   `Done`.

A task that is `In Progress` with no commits for a week is raised at the weekly meeting; if the
owner can't continue, it goes back to `Todo` and `Unassigned`. New tasks go at the end of their
milestone with the next free ID (the next one is **T36**).

Order of work, as in the proposal: FiQA end to end first (M1–M5), then SciFact, ACORD and the
larger models (M6), then the final report (M7). Every number goes in the experiment log,
[docs/experiments.md](docs/experiments.md).

## M0 — Setup: team workflow and NYU Torch HPC

| ID | Task | Owner | Status | Depends on | Due | Acceptance criteria |
| --- | --- | --- | --- | --- | --- | --- |
| T01 | Scaffold the repo: `docsearch` package, configs, scripts, Slurm templates, CI | Team | Done | — | TBD | `make lint` and `make test` pass; CI runs on every push to `main` and every pull request |
| T02 | Team workflow: this board, `CONTRIBUTING.md`, PR and issue templates, `CODEOWNERS`, changelog, experiment log, decision records, meeting notes | Team | Done | T01 | TBD | All linked from the README's Team workflow section |
| T03 | Publish the repo privately on GitHub, invite every member, create the `task`, `bug` and `experiment` issue labels, and put the repo's owner in the links in `.github/ISSUE_TEMPLATE/config.yml` | Unassigned | Todo | T02 | TBD | Repo is private; every member has accepted the invitation with write access; New issue offers the Task, Bug and Experiment forms, which apply their labels |
| T04 | Fill in `TEAM.md` and the handles in `.github/CODEOWNERS`; set the due dates on this board | Unassigned | Todo | T03 | TBD | No `CHANGE_ME` left in those files; GitHub shows no CODEOWNERS errors; no `TBD` due dates |
| T05 | NYU Torch access for every member: HPC account, the project's Slurm account, VPN, ssh to a login node | Unassigned | Todo | — | TBD | Every member can log in, and `sacctmgr show associations user=$USER` lists the project account |
| T06 | Torch environment per `docs/hpc_guide.md`: Python 3.11 venv on /scratch, `pip install -e ".[dev]"`, Hugging Face cache on /scratch, `.env` with `HF_TOKEN`, `data/`, `checkpoints/` and `results/` linked to /scratch | Unassigned | Todo | T05 | TBD | On a GPU node, `import torch, transformers, peft, bitsandbytes, vllm, pyserini` works, `torch.cuda.is_available()` is `True` and `java -version` reports 21 (needed by Pyserini) |
| T07 | Slurm templates: replace `--account=CHANGE_ME` in `slurm/*.sbatch`; check the A100 and L4 GPU names (`gpu:a100`, `gpu:l4`) and partitions with `sinfo` | Unassigned | Todo | T06 | TBD | A smoke job from each template shows the expected GPU in `nvidia-smi`; login host, partitions and GPU names written into `docs/hpc_guide.md` |

## M1 — FiQA data prep and BM25 retrieval

| ID | Task | Owner | Status | Depends on | Due | Acceptance criteria |
| --- | --- | --- | --- | --- | --- | --- |
| T08 | FiQA data prep: download the BEIR FiQA-2018 corpus, queries and qrels; loader in `src/docsearch/data` driven by `configs/datasets/fiqa.yaml` | `@thisisharshsah` | Done | T01 | TBD | Loader returns corpus, queries and qrels for train, dev and test; counts match BEIR (57,638 documents, 648 test queries); unit test on a tiny fixture |
| T09 | Evaluation harness: nDCG@10, Recall@100 and MRR@10 with `ir_measures` in `src/docsearch/evaluation`, run by `scripts/evaluate.py` | `@thisisharshsah` | Done | T08 | TBD | Unit test against a hand-computed toy run; every system in M1–M6 is scored by this one code path |
| T10 | BM25 retrieval: Pyserini index of the FiQA corpus; top 100 per query for train, dev and test with `scripts/retrieve_bm25.py`, saved as TREC run files | `@thisisharshsah` | Done | T08, T09 | TBD | Test nDCG@10 within 1 point of the BEIR BM25 reference (0.236); Recall@100 recorded; row in the experiment log |
| T11 | Training data: query, positive and BM25 hard-negative examples from the FiQA train split | `@thisisharshsah` | Done | T10 | TBD | Fixed seed; no dev or test query in the training data; negatives per query set in the training config; counts logged |

## M2 — QLoRA training of Qwen3-1.7B on A100

| ID | Task | Owner | Status | Depends on | Due | Acceptance criteria |
| --- | --- | --- | --- | --- | --- | --- |
| T12 | Yes/no relevance prompt and score, P(yes) from the next-token logits, shared by training and reranking | `@thisisharshsah` | In Review | T01 | TBD | Unit test checks the prompt text and that the score is P(yes) / (P(yes) + P(no)) on mocked logits |
| T13 | QLoRA training in `src/docsearch/training` and `scripts/train.py`: 4-bit NF4 Qwen3-1.7B base plus a LoRA adapter (PEFT, bitsandbytes), set by `configs/models/qwen3_1.7b.yaml` and `configs/training/qlora.yaml` | `@thisisharshsah` | In Review | T07, T11, T12 | TBD | A smoke run (about 50 steps on a small subset) on one A100 finishes, the loss falls and an adapter is saved |
| T14 | Full FiQA QLoRA training on one A100 with `slurm/train_a100.sbatch`, 3 seeds | Unassigned | Todo | T13 | TBD | Adapters in `checkpoints/` with their configs and git commit; peak GPU memory, training time and dev nDCG@10 in the experiment log |
| T15 | LoRA on a 16-bit (bf16) base with the same data and settings, for comparison | Unassigned | Todo | T14 | TBD | Peak memory, training time and dev nDCG@10 logged next to T14 |

## M3 — Reranking and evaluation on FiQA

| ID | Task | Owner | Status | Depends on | Due | Acceptance criteria |
| --- | --- | --- | --- | --- | --- | --- |
| T16 | Reranker in `src/docsearch/reranking` and `scripts/rerank.py`: batched scoring of the BM25 top 100 per query with the base model or base plus adapter; TREC run files out | `@thisisharshsah` | In Review | T07, T10, T12 | TBD | Zero-shot Qwen3-1.7B run on FiQA test; a second run gives the same nDCG@10 |
| T17 | Evaluate Qwen3-1.7B zero-shot, LoRA and QLoRA on FiQA test | Unassigned | Todo | T09, T15, T16 | TBD | nDCG@10 (mean ± std over 3 seeds), Recall@100 and MRR@10 in the experiment log; the tuned models beat BM25 |
| T18 | Baselines on the same BM25 top 100: RankLLaMA-13B at 16-bit on an A100, and monoT5-3B | Unassigned | Todo | T07, T09, T10 | TBD | Run files and metrics logged; checkpoints, prompt and maximum length recorded in a run note |
| T19 | Significance and success check: paired per-query tests against BM25 and RankLLaMA-13B | Unassigned | Todo | T17, T18 | TBD | Results table with p-values that states whether QLoRA Qwen3-1.7B is within 1 nDCG@10 point of RankLLaMA-13B |

## M4 — L4 latency and memory benchmark

| ID | Task | Owner | Status | Depends on | Due | Acceptance criteria |
| --- | --- | --- | --- | --- | --- | --- |
| T20 | Benchmark harness in `scripts/benchmark.py` with `configs/benchmark/latency.yaml`: latency per query (median, p95), documents per second, peak GPU memory with KV cache, energy per query | Unassigned | Todo | T16 | TBD | Warm-up excluded; fixed query set; output records GPU name, driver, configs and git commit |
| T21 | Qwen3-1.7B with its adapter on one L4 at 16-, 8- and 4-bit, with `slurm/bench_l4.sbatch` | Unassigned | Todo | T07, T14, T20 | TBD | Peak memory ≤ 24 GB with KV cache; latency, documents per second, memory and nDCG@10 for each precision in the experiment log |
| T22 | RankLLaMA-13B at 4-bit on the L4 | Unassigned | Todo | T18, T20 | TBD | The same metrics as T21, or the out-of-memory point recorded |
| T23 | Profiling with PyTorch Profiler and Nsight Systems; roofline for the prefill-heavy scoring | Unassigned | Todo | T21 | TBD | Top kernels, the bottleneck and the roofline speed limit written up in a run note |
| T24 | Optimizations one at a time: prefix caching, batch size, CUDA graphs, 20 vs 100 candidates | Unassigned | Todo | T23 | TBD | Each change measured against the same baseline; changes in latency, memory and nDCG@10 logged |

## M5 — Serving and demo

| ID | Task | Owner | Status | Depends on | Due | Acceptance criteria |
| --- | --- | --- | --- | --- | --- | --- |
| T25 | vLLM serving on the L4 in `src/docsearch/serving`: yes/no scoring with the adapter kept separate vs merged into the base | Unassigned | Todo | T14, T20 | TBD | Same nDCG@10 as `scripts/rerank.py` within noise; latency of merged vs separate logged |
| T26 | End-to-end search: query, BM25 top k, rerank, ranked documents with latency and peak memory | Unassigned | Todo | T10, T25 | TBD | One command starts it on an L4 node and answers a FiQA query with the top 10 documents |
| T27 | Demo: a live query at 16-bit vs 4-bit on one L4, and the accuracy, latency and memory trade-off chart | Unassigned | Todo | T21, T26 | TBD | Chart made by a script from logged results; demo rehearsed end to end |

## M6 — SciFact, ACORD and larger models (after FiQA end to end)

| ID | Task | Owner | Status | Depends on | Due | Acceptance criteria |
| --- | --- | --- | --- | --- | --- | --- |
| T28 | SciFact and ACORD data prep and BM25 top 100 | Unassigned | Todo | T08, T10 | TBD | `configs/datasets/scifact.yaml` and `configs/datasets/acord.yaml` added; counts and BM25 metrics logged |
| T29 | One adapter trained on all three datasets | Unassigned | Todo | T14, T28 | TBD | nDCG@10 on each dataset, compared with the FiQA-only adapter |
| T30 | LoRA vs QLoRA on Qwen3-4B and Qwen3-8B | Unassigned | Todo | T15, T21 | TBD | Peak memory, training time and nDCG@10 per model; answers whether a 4-bit 8B model outranks a 16-bit 1.7B model at equal latency |
| T31 | Baselines and the L4 benchmark on SciFact and ACORD | Unassigned | Todo | T18, T21, T28 | TBD | The FiQA results tables repeated for all three datasets |

## M7 — Final report and presentation

| ID | Task | Owner | Status | Depends on | Due | Acceptance criteria |
| --- | --- | --- | --- | --- | --- | --- |
| T32 | Results tables and figures generated by a script from the experiment log and `results/` | Unassigned | Todo | T19, T24 | TBD | One command regenerates every table and figure in the report |
| T33 | Final report: motivation, method, results, answers to the three research questions, limitations | Unassigned | Todo | T32 | TBD | Every number traces to a logged run (configs and commit); every member has reviewed it |
| T34 | Presentation and demo rehearsal | Unassigned | Todo | T27, T33 | TBD | Slides done; the demo runs on an L4 within the time slot |
| T35 | Release: reproduction steps in the README, CHANGELOG entry, tag `v1.0.0` | Unassigned | Todo | T33 | TBD | A fresh clone reproduces the main FiQA result by following the README |