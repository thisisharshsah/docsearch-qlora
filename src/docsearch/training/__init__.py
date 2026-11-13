"""LoRA / QLoRA training of the reranker.

``data`` and ``loss`` import torch lazily; ``trainer`` needs torch, transformers and peft
(the ``gpu`` extra) and is imported directly by ``scripts/train.py``.
"""

from docsearch.training.data import GroupCollator, group_size, read_groups
from docsearch.training.loss import group_softmax_loss

__all__ = ["GroupCollator", "group_size", "group_softmax_loss", "read_groups"]
