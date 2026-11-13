"""Score finished TREC run files against the qrels (nDCG@10, R@100, MRR@10).

This does not run a model. scripts/rerank.py runs the reranker and prints its own scores; use
this script for run files you already have, such as the BM25 runs.
"""

import json
from pathlib import Path
from typing import Annotated

import typer
import yaml

from docsearch.data import load_beir
from docsearch.evaluation import evaluate
from docsearch.retrieval import read_trec_run

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    dataset: Annotated[Path, typer.Option(help="Dataset config, e.g. configs/datasets/fiqa.yaml")],
    run: Annotated[list[Path], typer.Option(help="Run file(s) to score; repeat for several")],
    split: Annotated[str, typer.Option(help="Qrels split to score against")] = "test",
    output: Annotated[Path | None, typer.Option(help="Write the metrics as JSON here")] = None,
) -> None:
    """Score run files you already have against the qrels. This does not run a model;
    scripts/rerank.py runs the reranker and prints its own scores."""
    cfg = yaml.safe_load(dataset.read_text())
    qrels = load_beir(cfg["paths"]["raw"], splits=(split,)).qrels[split]
    results = {}
    typer.echo(f"{'run':<45}" + "".join(f"{m:>10}" for m in cfg["metrics"]))
    for path in run:
        scores = evaluate(read_trec_run(path), qrels, cfg["metrics"])
        results[str(path)] = scores
        typer.echo(f"{path.name:<45}" + "".join(f"{scores[m]:>10.4f}" for m in cfg["metrics"]))
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"split": split, "results": results}, indent=2))


if __name__ == "__main__":
    app()
