"""Reranker training data: (query, positive, BM25 hard negatives) groups.

One group per judged (query, positive document) pair in the training split. Negatives are sampled
without replacement from the query's BM25 top-k, skipping every document judged relevant for that
query; if the top-k runs short, random corpus documents fill the gap.
"""

from __future__ import annotations

import json
import random
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from docsearch.data.beir import BeirDataset
from docsearch.retrieval.runs import Run, top_k


@dataclass(frozen=True)
class TrainingGroup:
    qid: str
    query: str
    positive_id: str
    positive: str
    negative_ids: list[str]
    negatives: list[str]


def build_training_groups(
    dataset: BeirDataset,
    run: Run,
    *,
    split: str = "train",
    negatives_per_query: int = 7,
    depth: int = 100,
    seed: int = 42,
    exclude_splits: Iterable[str] = ("dev", "test"),
) -> list[TrainingGroup]:
    rng = random.Random(seed)
    excluded = {q for s in exclude_splits if s in dataset.qrels for q in dataset.qrels[s]}
    ranked = top_k(run, depth)
    all_doc_ids = list(dataset.corpus)
    groups: list[TrainingGroup] = []
    for qid in sorted(dataset.qrels[split]):
        if qid in excluded or qid not in dataset.queries:
            continue
        judged = dataset.qrels[split][qid]
        positives = sorted(d for d, rel in judged.items() if rel > 0 and d in dataset.corpus)
        pool = [d for d in ranked.get(qid, []) if d not in judged]
        for pos in positives:
            negs = rng.sample(pool, min(negatives_per_query, len(pool)))
            while len(negs) < negatives_per_query:
                d = rng.choice(all_doc_ids)
                if d not in judged and d not in negs:
                    negs.append(d)
            groups.append(
                TrainingGroup(
                    qid=qid,
                    query=dataset.queries[qid],
                    positive_id=pos,
                    positive=dataset.corpus[pos].contents,
                    negative_ids=negs,
                    negatives=[dataset.corpus[d].contents for d in negs],
                )
            )
    return groups


def write_groups(groups: Iterable[TrainingGroup], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for g in groups:
            f.write(json.dumps(asdict(g), ensure_ascii=False) + "\n")
            n += 1
    return n
