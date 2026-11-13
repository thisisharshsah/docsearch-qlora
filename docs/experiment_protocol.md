# Experiment protocol

## Research question

Can a Qwen3 reranker fine-tuned with LoRA/QLoRA, run on a single 24 GB L4, come within
**1 nDCG@10 point** of **RankLLaMA-13B** when reranking BM25 candidates?

## Datasets

| Dataset | Domain | Split used for evaluation |
| --- | --- | --- |
| FiQA | financial QA | test |
| SciFact | scientific claim verification | test |
| ACORD | legal contract clause retrieval | test |

## Systems compared

1. BM25 alone (lower bound)
2. Qwen3 zero-shot reranker (no fine-tuning)
3. Qwen3 + LoRA (bf16 base)
4. Qwen3 + QLoRA (4-bit NF4 base)
5. RankLLaMA-13B reranking the same BM25 top-100 (target)

All rerankers see the **same BM25 top-100** per query, so differences come only from the reranker.

## Metrics

- **Quality:** nDCG@10 (primary), R@100 (first-stage ceiling), MRR@10
- **Efficiency:** p50/p95 latency per query, queries/sec, peak GPU memory, training GPU-hours

## Success criteria

- Peak GPU memory ≤ 24 GB for inference on the L4
- nDCG@10 within 1.0 point of RankLLaMA-13B on each dataset

## Controls

- Fixed seeds (`seed` in the training config); report mean ± std over 3 seeds
- Paired significance test (paired t-test or randomization test) per query against baselines
- Ablations: LoRA rank (8/16/32), number of hard negatives, max sequence length, 4-bit vs bf16
- Every result row records the exact configs and git commit that produced it
