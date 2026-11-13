"""Pointwise yes/no reranker on a Hugging Face causal LM, optionally with a LoRA adapter (T16).

torch, transformers and peft are imported lazily so the rest of the package runs without them.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from docsearch.reranking.prompt import RelevancePrompt
from docsearch.retrieval.runs import Run

PRECISIONS = ("bf16", "8bit", "4bit")


@dataclass
class RerankStats:
    queries: int = 0
    pairs: int = 0
    seconds: float = 0.0
    query_latency_ms: list[float] = field(default_factory=list)
    peak_gpu_mem_gb: float | None = None  # max allocated by tensors (weights, activations, KV)
    peak_gpu_reserved_gb: float | None = None  # max held by the caching allocator
    device: str = "cpu"

    def summary(self) -> dict[str, Any]:
        lat = sorted(self.query_latency_ms)

        def pct(p: float) -> float | None:
            return lat[min(len(lat) - 1, int(p * len(lat)))] if lat else None

        return {
            "device": self.device,
            "queries": self.queries,
            "pairs": self.pairs,
            "seconds": round(self.seconds, 2),
            "docs_per_sec": round(self.pairs / self.seconds, 1) if self.seconds else None,
            "latency_p50_ms": pct(0.5),
            "latency_p95_ms": pct(0.95),
            "peak_gpu_mem_gb": self.peak_gpu_mem_gb,
            "peak_gpu_reserved_gb": self.peak_gpu_reserved_gb,
        }


def cap_gpu_memory(budget_gb: float, device: int = 0) -> float:
    """Limit this process to ``budget_gb`` of GPU memory, e.g. 24 to emulate an L4 on an A100.

    Allocations past the cap raise out-of-memory, as they would on the smaller GPU. Returns the
    fraction of the device that was allowed.
    """
    import torch

    total = torch.cuda.get_device_properties(device).total_memory
    fraction = min(1.0, budget_gb * 2**30 / total)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    return fraction


def load_model(
    model_id: str,
    *,
    precision: str = "bf16",
    adapter: str | None = None,
    revision: str = "main",
    attn_implementation: str | None = "sdpa",
    device: str | None = None,
):
    """Return (model, tokenizer) ready for scoring. ``precision`` sets the base weights."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, got {precision!r}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    kwargs: dict[str, Any] = {"revision": revision}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    if precision == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        kwargs["device_map"] = {"": 0}
    elif precision == "8bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["dtype"] = torch.bfloat16 if device == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    tok.padding_side = "left"  # the scored position is always the last one
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    if "device_map" not in kwargs:
        model.to(device)
    model.eval()
    return model, tok


class YesNoReranker:
    def __init__(self, model, tokenizer, prompt: RelevancePrompt, batch_size: int = 32):
        self.model, self.tok, self.prompt, self.batch_size = model, tokenizer, prompt, batch_size
        self.yes_id, self.no_id = prompt.answer_ids(tokenizer)

    @property
    def device(self):
        return next(self.model.parameters()).device

    def score_texts(self, texts: Sequence[str]) -> list[float]:
        """Log-odds of "yes" for each rendered prompt; batches are length-sorted to cut padding.

        Ranking uses logit_yes - logit_no, which orders documents exactly like
        P(yes) / (P(yes) + P(no)) but does not saturate to 0 or 1 in float32, where ties
        would scramble the ranking.
        """
        import torch

        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        scores = [0.0] * len(texts)
        with torch.inference_mode():
            for start in range(0, len(order), self.batch_size):
                idx = order[start : start + self.batch_size]
                enc = self.tok(
                    [texts[i] for i in idx],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                ).to(self.device)
                # left padding: positions must count real tokens only, or scores depend on the batch
                pos = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
                logits = self.model(**enc, position_ids=pos, logits_to_keep=1).logits[:, -1].float()
                p = (logits[:, self.yes_id] - logits[:, self.no_id]).tolist()  # log-odds of yes
                for i, s in zip(idx, p, strict=True):
                    scores[i] = s
        return scores

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        return self.score_texts([self.prompt.render(self.tok, query, d) for d in documents])

    def rerank(
        self,
        candidates: Mapping[str, Sequence[str]],
        queries: Mapping[str, str],
        corpus: Mapping[str, str],
        stats: RerankStats | None = None,
    ) -> Run:
        """Rerank each query's candidate doc IDs; one forward sweep per query, timed."""
        import torch

        stats = stats if stats is not None else RerankStats()
        cuda = self.device.type == "cuda"
        stats.device = torch.cuda.get_device_name(self.device) if cuda else "cpu"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        run: Run = {}
        t_all = time.perf_counter()
        for qid, doc_ids in candidates.items():
            t0 = time.perf_counter()
            scores = self.score(queries[qid], [corpus[d] for d in doc_ids])
            if cuda:
                torch.cuda.synchronize(self.device)
            stats.query_latency_ms.append((time.perf_counter() - t0) * 1e3)
            run[qid] = dict(zip(doc_ids, scores, strict=True))
            stats.queries += 1
            stats.pairs += len(doc_ids)
        stats.seconds += time.perf_counter() - t_all
        if cuda:
            gib = 2**30
            stats.peak_gpu_mem_gb = round(torch.cuda.max_memory_allocated(self.device) / gib, 2)
            stats.peak_gpu_reserved_gb = round(torch.cuda.max_memory_reserved(self.device) / gib, 2)
        return run
