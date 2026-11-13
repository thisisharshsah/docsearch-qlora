"""Build reranker training groups (query, positive, BM25 hard negatives) from the train split."""

import json
from collections import Counter
from pathlib import Path
from typing import Annotated

import typer
import yaml

from docsearch.data import build_training_groups, load_beir, write_groups
from docsearch.retrieval import read_trec_run

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    dataset: Annotated[Path, typer.Option(help="Dataset config, e.g. configs/datasets/fiqa.yaml")],
    training: Annotated[Path, typer.Option(help="Training config (negatives, seed)")] = Path(
        "configs/training/qlora.yaml"
    ),
    run: Annotated[Path | None, typer.Option(help="BM25 run on the train split")] = None,
) -> None:
    cfg = yaml.safe_load(dataset.read_text())
    tcfg = yaml.safe_load(training.read_text())
    data = load_beir(cfg["paths"]["raw"])
    run = run or Path(cfg["paths"]["runs"]) / f"bm25_{cfg['bm25']['backend']}_train.trec"
    groups = build_training_groups(
        data,
        read_trec_run(run),
        negatives_per_query=tcfg["data"]["negatives_per_query"],
        depth=cfg["bm25"]["top_k"],
        seed=tcfg["seed"],
    )
    out = Path(cfg["paths"]["training"])
    n = write_groups(groups, out)
    per_query = Counter(g.qid for g in groups)
    stats = {
        "groups": n,
        "queries": len(per_query),
        "negatives_per_group": tcfg["data"]["negatives_per_query"],
        "seed": tcfg["seed"],
        "positives_per_query": dict(sorted(Counter(per_query.values()).items())),
    }
    (out.parent / "train_groups.stats.json").write_text(json.dumps(stats, indent=2))
    typer.echo(f"[build_training_data] {stats} -> {out}")


if __name__ == "__main__":
    app()
