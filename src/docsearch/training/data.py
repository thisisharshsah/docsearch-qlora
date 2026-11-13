"""Training batches for the yes/no reranker.

A training group is one query with its positive document first and its BM25 hard negatives after
it (``scripts/build_training_data.py``). The collator renders each pair with the reranker's own
prompt, so training and scoring see the same inputs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docsearch.reranking.prompt import RelevancePrompt


def read_groups(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Training groups from a JSONL file, optionally only the first ``limit``."""
    groups = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                groups.append(json.loads(line))
                if limit is not None and len(groups) >= limit:
                    break
    if not groups:
        raise ValueError(f"no training groups in {path}; run scripts/build_training_data.py")
    return groups


def group_size(groups: list[dict[str, Any]]) -> int:
    """Documents per group (positive plus negatives); every group must have the same size."""
    sizes = {1 + len(g["negatives"]) for g in groups}
    if len(sizes) != 1:
        raise ValueError(f"groups have different sizes {sorted(sizes)}")
    return sizes.pop()


@dataclass
class GroupCollator:
    """Batch of groups as one left-padded tensor batch, each group's positive first."""

    tokenizer: Any
    prompt: RelevancePrompt

    def __call__(self, groups: list[dict[str, Any]]) -> dict[str, Any]:
        texts = [
            self.prompt.render(self.tokenizer, g["query"], doc)
            for g in groups
            for doc in [g["positive"], *g["negatives"]]
        ]
        self.tokenizer.padding_side = "left"  # the scored token is the last one
        enc = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        # positions count real tokens only, as in YesNoReranker.score_texts
        enc["position_ids"] = (enc["attention_mask"].cumsum(-1) - 1).clamp(min=0)
        return dict(enc)
