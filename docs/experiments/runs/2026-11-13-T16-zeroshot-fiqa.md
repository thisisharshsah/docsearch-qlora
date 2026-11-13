# 2026-11-13-T16-zeroshot-fiqa

| Field | Value |
| --- | --- |
| Task | T16 (first reranker run) in TASKS.md |
| Owner | `@thisisharshsah` |
| Status | done |
| Branch and commit | `feat/T08-T11-fiqa-m1`, working tree at `e5dd5eb` plus the log-odds scoring fix |

## Question

How does Qwen3-1.7B rank the BM25 top 100 zero-shot, with no fine-tuning, and what do memory and
latency look like on one GPU?

## Setup

| Field | Value |
| --- | --- |
| Dataset and split | FiQA test, 648 queries |
| Candidates | BM25 top 100 from `2026-11-13-T10-bm25-fiqa` |
| Model and method | `Qwen/Qwen3-1.7B`, zero-shot, yes/no prompt, ranked by logit(yes) - logit(no) |
| Inference engine and precision | Transformers, bf16, SDPA attention, batch 32, `logits_to_keep=1` |
| Memory cap | 24 GB (`--memory-budget-gb 24`, the L4 budget) |
| Configs | `configs/datasets/fiqa.yaml`, `configs/models/qwen3_1.7b.yaml` |

## Cluster

| Field | Value |
| --- | --- |
| Cluster | NYU Burst, account `ece_gy_9143_b-2026fa`, partition `c12m85-a100-1` |
| GPU and node | NVIDIA A100-SXM4-40GB, driver 610.43.02, node b-19-194 (L4 partition did not start) |
| Software | torch 2.15.0+cu132, transformers 5.22.2 |
| Wall time | 852 s for 64,800 pairs |

## Results

| Metric | Qwen3-1.7B zero-shot | BM25 (same queries) |
| --- | --- | --- |
| nDCG@10 | 0.1771 | 0.2363 |
| Recall@100 | 0.5394 | 0.5394 |
| MRR@10 | 0.2139 | 0.2963 |
| Peak GPU memory, allocated / reserved (GB) | 5.97 / 8.39 | — |
| Latency per query, median / p95 (ms) | 1336 / 1507 | — |
| Documents per second | 76.0 | — |

## Notes

- The first attempt scored with P(yes) = sigmoid(logit_yes - logit_no). In float32 most scores
  saturated to exactly 0 or 1, so the run file had ties; scoring now uses the log-odds, which
  has the same order and no saturation. A spot check confirmed the prompt, the yes/no token IDs
  (9693, 2152) and that batched and single-pair scores agree.
- Zero-shot Qwen3-1.7B is below BM25 by 5.9 nDCG@10 points: the general chat model is not a
  reranker out of the box, so in-domain (Q)LoRA tuning (M2) is required, not optional.
- Memory is far under the 24 GB budget, so the bottleneck is throughput: about 38k tokens/s of
  prefill (100 pairs of about 500 tokens per query). Batch size, FlashAttention and vLLM (M4, M5)
  are the levers.
