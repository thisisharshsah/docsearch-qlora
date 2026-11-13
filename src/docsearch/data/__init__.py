"""Dataset loading and training-data construction."""

from docsearch.data.beir import BeirDataset, Document, Qrels, load_beir, read_qrels
from docsearch.data.training import TrainingGroup, build_training_groups, write_groups

__all__ = [
    "BeirDataset",
    "Document",
    "Qrels",
    "TrainingGroup",
    "build_training_groups",
    "load_beir",
    "read_qrels",
    "write_groups",
]
