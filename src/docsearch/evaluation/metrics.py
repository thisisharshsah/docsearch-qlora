"""Ranking metrics. Every system in the project is scored by :func:`evaluate`.

Metric names follow ``ir_measures`` (``nDCG@10``, ``R@100``, ``RR@10``); ``MRR@10`` is accepted as
an alias of ``RR@10``. Queries with no retrieved documents score 0, as in ``trec_eval -c``.
"""

from __future__ import annotations

from collections.abc import Sequence

import ir_measures

from docsearch.data.beir import Qrels
from docsearch.retrieval.runs import Run

ALIASES = {"MRR@10": "RR@10"}


def _parse(names: Sequence[str]) -> dict[str, object]:
    return {name: ir_measures.parse_measure(ALIASES.get(name, name)) for name in names}


def evaluate(
    run: Run, qrels: Qrels, metrics: Sequence[str] = ("nDCG@10", "R@100", "MRR@10")
) -> dict[str, float]:
    """Mean of each metric over every judged query in ``qrels``."""
    per_query = evaluate_per_query(run, qrels, metrics)
    n = len(qrels)
    return {m: sum(v.values()) / n if n else 0.0 for m, v in per_query.items()}


def evaluate_per_query(
    run: Run, qrels: Qrels, metrics: Sequence[str] = ("nDCG@10", "R@100", "MRR@10")
) -> dict[str, dict[str, float]]:
    """Per-query scores for paired significance tests; missing queries get 0."""
    measures = _parse(metrics)
    by_measure = {v: k for k, v in measures.items()}
    out: dict[str, dict[str, float]] = {m: dict.fromkeys(qrels, 0.0) for m in metrics}
    judged_run = {q: d for q, d in run.items() if q in qrels}
    for m in ir_measures.iter_calc(list(measures.values()), qrels, judged_run):
        out[by_measure[m.measure]][m.query_id] = float(m.value)
    return out
