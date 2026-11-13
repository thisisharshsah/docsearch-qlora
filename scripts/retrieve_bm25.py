"""BM25 first-stage retrieval: index a corpus and write a TREC run file."""

from pathlib import Path
from typing import Annotated

import typer
import yaml

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    dataset: Annotated[Path, typer.Option(help="Dataset config, e.g. configs/datasets/fiqa.yaml")],
    top_k: Annotated[int, typer.Option(help="Candidates to retrieve per query")] = 100,
    split: Annotated[str, typer.Option(help="Query split to retrieve for")] = "test",
) -> None:
    """Build (or load) the BM25 index and retrieve the top-k documents per query."""
    cfg = yaml.safe_load(dataset.read_text())
    typer.echo(f"[retrieve_bm25] dataset={cfg['name']} split={split} top_k={top_k}")
    typer.echo("TODO: implement in docsearch.retrieval")


if __name__ == "__main__":
    app()
