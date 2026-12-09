"""Pointwise cross-encoder reranker (e.g. MS MARCO MiniLM) for baseline comparisons.

``sentence-transformers`` is imported lazily so the rest of the package runs without it.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from typing import Any

from docsearch.reranking.reranker import RerankStats
from docsearch.retrieval.runs import Run


def load_cross_encoder(model_id: str, *, device: str | None = None, max_length: int | None = None):
    """Return a ``sentence_transformers.CrossEncoder`` ready for scoring."""
    from sentence_transformers import CrossEncoder

    kwargs: dict[str, Any] = {}
    if device is not None:
        kwargs["device"] = device
    if max_length is not None:
        kwargs["max_length"] = max_length
    return CrossEncoder(model_id, **kwargs)


class CrossEncoderReranker:
    def __init__(self, model, batch_size: int = 32):
        self.model = model
        self.batch_size = batch_size

    @property
    def device(self) -> str:
        model = self.model.model if hasattr(self.model, "model") else None
        if model is not None:
            try:
                return str(next(model.parameters()).device)
            except StopIteration:
                pass
        return "cpu"

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        scores = self.model.predict(
            [(query, document) for document in documents],
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(score) for score in scores]

    def rerank(
        self,
        candidates: Mapping[str, Sequence[str]],
        queries: Mapping[str, str],
        corpus: Mapping[str, str],
        stats: RerankStats | None = None,
    ) -> Run:
        """Rerank each query's candidate doc IDs; one predict call per query, timed."""
        stats = stats if stats is not None else RerankStats()
        device = self.device
        torch = None
        cuda = device.startswith("cuda")
        if cuda:
            try:
                import torch as _torch

                torch = _torch
                cuda = torch.cuda.is_available()
            except ImportError:
                cuda = False
        stats.device = torch.cuda.get_device_name(device) if cuda and torch else device
        if cuda and torch:
            torch.cuda.reset_peak_memory_stats(device)
        run: Run = {}
        t_all = time.perf_counter()
        for qid, doc_ids in candidates.items():
            t0 = time.perf_counter()
            scores = self.score(queries[qid], [corpus[d] for d in doc_ids])
            if cuda and torch:
                torch.cuda.synchronize(device)
            stats.query_latency_ms.append((time.perf_counter() - t0) * 1e3)
            run[qid] = dict(zip(doc_ids, scores, strict=True))
            stats.queries += 1
            stats.pairs += len(doc_ids)
        stats.seconds += time.perf_counter() - t_all
        if cuda and torch:
            gib = 2**30
            stats.peak_gpu_mem_gb = round(torch.cuda.max_memory_allocated(device) / gib, 2)
            stats.peak_gpu_reserved_gb = round(torch.cuda.max_memory_reserved(device) / gib, 2)
        return run
