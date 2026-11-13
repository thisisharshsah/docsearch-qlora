# Decision records

Decisions that are hard to undo go here: a model, library, dataset, metric, hardware target or
part of the experiment protocol. Smaller choices go in the pull request or the meeting note.

## How to add one

1. Copy the template in [decisions/0000-template.md](decisions/0000-template.md) to the end of
   this file as a new section, `# NNNN. <title>`, with the next free number. Add a row to the
   index below.
2. Open a pull request on a `docs/` branch with the status `Proposed`, and discuss it there or at
   the weekly meeting.
3. Before merging, set the status to `Accepted` or `Rejected`. Rejected records are kept too.
4. Never rewrite an accepted record. Write a new one that supersedes it, and set the old one's
   status to `Superseded by NNNN`.

## Index

| # | Decision | Status | Date |
| --- | --- | --- | --- |
| 0001 | [Stack choices](#0001-stack-choices) | Proposed | 2026-11-12 |

---

# 0001. Stack choices

- **Status:** Proposed; to be accepted or amended at the kickoff ([meetings/kickoff.md](meetings/kickoff.md))
- **Date:** 2026-11-12
- **Deciders:** CHANGE_ME (the team's GitHub handles)
- **Related:** the project proposal, *Document Search on a Low-Cost GPU with Quantized LoRA*; every milestone in [TASKS.md](../TASKS.md)

## Context

The proposal's goal is to match RankLLaMA-13B, whose 16-bit weights (26 GB) exceed a 24 GB NVIDIA
L4, with a small Qwen3 model and one domain-tuned LoRA adapter on one L4, KV cache included. BM25
retrieves 100 candidates per query, the model scores each query–document pair with a yes/no
relevance prompt, and the documents are ranked by that score. Success means fitting in 24 GB with
the KV cache, coming within 1 nDCG@10 point of RankLLaMA-13B, and beating BM25. The work runs on
NYU HPC GPUs under Slurm. This record fixes the stack so that every task builds on the same
pieces; most of it comes from the proposal, the rest from the repo scaffold.

## Decision

| Area | Choice |
| --- | --- |
| Language and packaging | Python 3.11; the `docsearch` package in `src/`, installed in editable mode; dependencies in `pyproject.toml` |
| Configs and scripts | YAML files in `configs/` for datasets, models, training and benchmarks, read with PyYAML; command-line scripts in `scripts/` with Typer; Slurm jobs take configs through `--export` |
| Datasets | FiQA end to end first, then SciFact and ACORD, all with human relevance labels; sources and splits in `configs/datasets/` |
| First stage | BM25 with Pyserini (Lucene), top 100 per query, saved as TREC run files; `rank_bm25` only for small tests without Java |
| Reranker models | Qwen3-1.7B first, then Qwen3-4B and Qwen3-8B |
| Relevance score | A yes/no prompt per query–document pair; the score is P(yes) / (P(yes) + P(no)) from the next-token logits: one forward pass per pair, no generation |
| Fine-tuning | Hugging Face Transformers and PEFT; LoRA adapters, ending with one adapter for all three datasets; QLoRA (a 4-bit NF4 base from bitsandbytes) compared against LoRA on a 16-bit base |
| Inference and serving | vLLM on the L4 at 16-, 8- and 4-bit weights, with the adapter merged into the base vs kept separate; Transformers as the reference for correctness |
| Evaluation | `ir_measures`: nDCG@10 (primary), Recall@100 and MRR@10; paired per-query significance tests; mean ± std over 3 seeds for trained models |
| Baselines | BM25; RankLLaMA-13B, 16-bit on an A100 and 4-bit on the L4; monoT5-3B; all rerank the same BM25 top 100 |
| Profiling | PyTorch Profiler and Nsight Systems, with a roofline for the speed limit |
| Compute | NYU HPC under Slurm: an A100 40 GB for training (QLoRA's peak memory must still stay within 24 GB) and for the 16-bit baselines; one 24 GB L4 for every latency and memory number |
| Tooling | ruff (lint and format), pytest and pre-commit; GitHub Actions runs lint and the unit tests without a GPU |

## Alternatives considered

| Option | Why not |
| --- | --- |
| Full fine-tuning | Needs gradients and optimizer states for every weight, several times the memory of LoRA; the project asks what adapters and 4-bit bases cost |
| Dense first-stage retrieval | The proposal fixes BM25, so differences between systems come only from the reranker; BM25 needs no GPU |
| Listwise reranking by generation | Generates many tokens per query; a pointwise yes/no score needs one forward pass per pair, as in monoT5 |
| Transformers alone for serving | vLLM brings the paged KV cache, prefix caching and CUDA graphs that the proposal sets out to tune; Transformers stays as the reference |
| `rank_bm25` as the main BM25 | Pure Python and slow on a full corpus; Pyserini reproduces the published BEIR BM25 results |
| Hydra or OmegaConf for configs | Plain YAML is enough for a handful of files and keeps the Slurm templates simple |
| An experiment tracker such as W&B or MLflow | A log in the repo is reviewed in pull requests and needs no accounts; a tracker can be added later |

## Consequences

- The GPU stack (torch, vLLM, bitsandbytes, Pyserini) installs on the Linux GPU nodes; laptops and
  CI only lint and run the unit tests.
- Pyserini needs Java 21 on the cluster (T06).
- Training, reranking and serving share one prompt and one score function (T12); a change to
  either changes every result, so it needs a new decision record.
- vLLM's support for LoRA adapters on 8- and 4-bit weights depends on the quantization method and
  the vLLM version: check it on the L4 early (T21, T25).
- An adapter trained on a 4-bit base may score differently on a 16-bit base or once merged into
  it; T25 measures this.
- Every latency and memory number comes from a whole L4 node (`--exclusive`), so the numbers are
  comparable across runs.

## Follow-ups

- T06 and T07: the environment and the Slurm templates on NYU Torch.
- After T21: a decision record for the 8- and 4-bit quantization methods used in serving.