"""Load BEIR-format datasets (FiQA, SciFact, ...) from a local folder.

Layout, as in the BEIR zips and the ``BeIR/*`` Hugging Face mirrors::

    <root>/corpus.jsonl        {"_id", "title", "text"}
    <root>/queries.jsonl       {"_id", "text"}
    <root>/qrels/<split>.tsv   query-id  corpus-id  score   (with a header row)
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

Qrels = dict[str, dict[str, int]]


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str

    @property
    def contents(self) -> str:
        """Title and body joined, the text that is indexed and reranked."""
        return f"{self.title} {self.text}".strip() if self.title else self.text


@dataclass
class BeirDataset:
    name: str
    corpus: dict[str, Document]
    queries: dict[str, str]
    qrels: dict[str, Qrels] = field(default_factory=dict)

    def split_queries(self, split: str) -> dict[str, str]:
        """Queries that have at least one judgement in ``split``."""
        judged = self.qrels[split]
        return {qid: self.queries[qid] for qid in judged if qid in self.queries}

    def stats(self) -> dict[str, int]:
        out = {"documents": len(self.corpus), "queries": len(self.queries)}
        for split, qrels in self.qrels.items():
            out[f"{split}_queries"] = len(qrels)
            out[f"{split}_judgements"] = sum(len(d) for d in qrels.values())
        return out


def _read_jsonl(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def read_qrels(path: Path) -> Qrels:
    qrels: Qrels = {}
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if not row or row[0] == "query-id":
                continue
            qid, did, score = row[0], row[1], int(row[2])
            qrels.setdefault(qid, {})[did] = score
    return qrels


def load_beir(root: str | Path, splits: tuple[str, ...] = ("train", "dev", "test")) -> BeirDataset:
    """Load corpus, queries and the qrels of every split present under ``root``."""
    root = Path(root)
    if not (root / "corpus.jsonl").exists():
        raise FileNotFoundError(f"{root}/corpus.jsonl not found; download the dataset first")
    corpus = {
        str(r["_id"]): Document(str(r["_id"]), r.get("title") or "", r.get("text") or "")
        for r in _read_jsonl(root / "corpus.jsonl")
    }
    queries = {str(r["_id"]): r["text"] for r in _read_jsonl(root / "queries.jsonl")}
    qrels = {
        s: read_qrels(root / "qrels" / f"{s}.tsv")
        for s in splits
        if (root / "qrels" / f"{s}.tsv").exists()
    }
    return BeirDataset(name=root.name, corpus=corpus, queries=queries, qrels=qrels)
