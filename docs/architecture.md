# Architecture

## Pipeline

```
query ──► BM25 (Pyserini / rank_bm25) ──► top-k candidates (k=100)
                                              │
                                              ▼
                  Qwen3 + LoRA/QLoRA adapter (pointwise yes/no scoring)
                                              │
                                              ▼
                                    reranked list ──► nDCG@10, R@100, MRR@10
```

1. **First stage — BM25.** Cheap lexical retrieval over the full corpus; sets the recall ceiling
   (R@100) for everything downstream.
2. **Second stage — reranker.** A Qwen3 causal LM scores each `(query, document)` pair as
   `logit("yes") - logit("no")`. Only LoRA adapters are trained; the base can be loaded in 4-bit
   NF4 (QLoRA) to fit the 24 GB L4 budget.

## Package layout (`src/docsearch/`)

| Subpackage | Responsibility |
| --- | --- |
| `data` | Load corpora, queries and qrels (FiQA, SciFact, ACORD); build training pairs with BM25 hard negatives |
| `retrieval` | BM25 indexing and search; read/write TREC run files |
| `reranking` | Prompt formatting, batched scoring, adapter loading (transformers and vLLM backends) |
| `training` | LoRA/QLoRA setup (peft + bitsandbytes), training loop, checkpointing |
| `evaluation` | Metrics via `ir_measures`, significance tests, result tables |
| `serving` | Inference engines, latency/memory benchmarking, optional HTTP service |

## Configs

Every run is fully described by YAML files under `configs/` (dataset, model, training,
benchmark). Scripts in `scripts/` are thin typer CLIs that load configs and call the package.

## Artifacts

| Folder | Contents | In git |
| --- | --- | --- |
| `data/` | raw and processed datasets, BM25 indexes | no |
| `checkpoints/` | LoRA adapters | no |
| `results/` | run files, metrics, benchmark JSONL | no |
