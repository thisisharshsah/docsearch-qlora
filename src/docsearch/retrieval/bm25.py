"""BM25 first-stage retrieval.

Two backends behind one interface:

* ``native``: a vectorized, Lucene-formula BM25 on a sparse matrix. Pure Python (NumPy/SciPy),
  runs on a laptop, used for development and CI.
* ``pyserini``: Anserini/Lucene through Pyserini (needs Java 21), the reference implementation
  used for reported numbers on the cluster.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from scipy import sparse

from docsearch.retrieval.analyzer import analyze
from docsearch.retrieval.runs import Run


class Retriever(Protocol):
    def search(self, queries: Mapping[str, str], k: int) -> Run: ...


@dataclass
class NativeBM25:
    """Lucene BM25 with precomputed term weights.

    idf = ln(1 + (N - df + 0.5) / (df + 0.5)) and tf = f / (f + k1 (1 - b + b dl / avgdl)).
    """

    doc_ids: list[str]
    vocab: dict[str, int]
    weights: sparse.csr_matrix  # terms x docs, precomputed BM25 term weights
    k1: float = 0.9
    b: float = 0.4

    @classmethod
    def build(cls, docs: Iterable[tuple[str, str]], k1: float = 0.9, b: float = 0.4) -> NativeBM25:
        doc_ids: list[str] = []
        vocab: dict[str, int] = {}
        rows: list[int] = []
        cols: list[int] = []
        lengths: list[int] = []
        for i, (did, text) in enumerate(docs):
            doc_ids.append(did)
            tokens = analyze(text)
            lengths.append(len(tokens))
            for tok in tokens:
                rows.append(i)
                cols.append(vocab.setdefault(tok, len(vocab)))
        n_docs = len(doc_ids)
        tf = sparse.csr_matrix(
            (np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_docs, len(vocab))
        )
        tf.sum_duplicates()
        dl = np.asarray(lengths, dtype=np.float32)
        avgdl = float(dl.mean()) if n_docs else 1.0
        df = np.bincount(tf.indices, minlength=len(vocab)).astype(np.float32)
        idf = np.log1p((n_docs - df + 0.5) / (df + 0.5))
        norm = k1 * (1.0 - b + b * dl / avgdl)  # per document
        tf = tf.tocoo()
        w = tf.data / (tf.data + norm[tf.row]) * idf[tf.col]
        weights = sparse.csr_matrix(
            (w.astype(np.float32), (tf.col, tf.row)), shape=(len(vocab), n_docs)
        )
        return cls(doc_ids=doc_ids, vocab=vocab, weights=weights, k1=k1, b=b)

    def _query_matrix(self, texts: list[str]) -> sparse.csr_matrix:
        rows, cols = [], []
        for i, text in enumerate(texts):
            for tok in analyze(text):
                j = self.vocab.get(tok)
                if j is not None:
                    rows.append(i)
                    cols.append(j)
        data = np.ones(len(rows), dtype=np.float32)
        return sparse.csr_matrix((data, (rows, cols)), shape=(len(texts), len(self.vocab)))

    def search(self, queries: Mapping[str, str], k: int = 100, batch_size: int = 256) -> Run:
        qids = list(queries)
        run: Run = {}
        for start in range(0, len(qids), batch_size):
            batch = qids[start : start + batch_size]
            scores = (self._query_matrix([queries[q] for q in batch]) @ self.weights).toarray()
            kk = min(k, scores.shape[1])
            top = np.argpartition(-scores, kk - 1, axis=1)[:, :kk]
            for row, qid in enumerate(batch):
                idx = top[row][scores[row, top[row]] > 0]
                run[qid] = {self.doc_ids[j]: float(scores[row, j]) for j in idx}
        return run

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(path / "weights.npz", self.weights)
        meta = {"doc_ids": self.doc_ids, "vocab": self.vocab, "k1": self.k1, "b": self.b}
        (path / "meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> NativeBM25:
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text())
        return cls(
            doc_ids=meta["doc_ids"],
            vocab=meta["vocab"],
            weights=sparse.load_npz(path / "weights.npz").tocsr(),
            k1=meta["k1"],
            b=meta["b"],
        )


@dataclass
class PyseriniBM25:
    """Pyserini Lucene searcher; ``index`` is a local path or a prebuilt name such as
    ``beir-v1.0.0-fiqa.flat``."""

    index: str
    k1: float = 0.9
    b: float = 0.4
    threads: int = 8

    def search(self, queries: Mapping[str, str], k: int = 100) -> Run:
        from pyserini.search.lucene import LuceneSearcher  # optional, needs Java 21

        searcher = (
            LuceneSearcher(self.index)
            if Path(self.index).exists()
            else LuceneSearcher.from_prebuilt_index(self.index)
        )
        searcher.set_bm25(self.k1, self.b)
        qids = list(queries)
        hits = searcher.batch_search([queries[q] for q in qids], qids, k=k, threads=self.threads)
        return {qid: {h.docid: float(h.score) for h in hits[qid]} for qid in qids}
