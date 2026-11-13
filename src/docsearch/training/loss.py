"""Listwise loss over each group's relevance scores."""

from __future__ import annotations


def group_softmax_loss(scores, group_size: int):
    """Cross-entropy over each group with the positive at index 0.

    ``scores`` holds one log-odds of "yes" per row, rows ordered group by group with the positive
    first (see ``GroupCollator``). This is the localized contrastive loss used to train rerankers
    such as RankLLaMA: the positive must outscore the hard negatives retrieved for the same query.
    """
    import torch
    import torch.nn.functional as F

    grouped = scores.view(-1, group_size)
    target = torch.zeros(grouped.size(0), dtype=torch.long, device=grouped.device)
    return F.cross_entropy(grouped, target)
