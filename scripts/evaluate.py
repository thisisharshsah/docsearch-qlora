"""Evaluate TREC run files against qrels (nDCG@10, R@100, MRR@10)."""

from pathlib import Path
from typing import Annotated

import typer
import yaml

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    dataset: Annotated[Path, typer.Option(help="Dataset config, e.g. configs/datasets/fiqa.yaml")],
    run: Annotated[
        list[Path] | None, typer.Option(help="Run file(s) to score; repeat for several")
    ] = None,
) -> None:
    """Compute the dataset's configured metrics for each run file."""
    cfg = yaml.safe_load(dataset.read_text())
    runs = run or [Path(cfg["paths"]["bm25_run"])]
    typer.echo(f"[evaluate] dataset={cfg['name']} metrics={cfg['metrics']}")
    for path in runs:
        typer.echo(f"  run: {path}")
    typer.echo("TODO: implement in docsearch.evaluation")


if __name__ == "__main__":
    app()
