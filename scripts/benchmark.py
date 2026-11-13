"""Benchmark reranker latency, throughput and peak GPU memory."""

from pathlib import Path
from typing import Annotated

import typer
import yaml

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    config: Annotated[
        Path, typer.Option(help="Benchmark config, e.g. configs/benchmark/latency.yaml")
    ],
) -> None:
    """Sweep engines, precisions and batch sizes; append results as JSON lines."""
    cfg = yaml.safe_load(config.read_text())
    typer.echo(
        f"[benchmark] {cfg['name']} engines={cfg['engines']} precisions={cfg['precisions']} "
        f"batch_sizes={cfg['batch_sizes']} -> {cfg['output']}"
    )
    typer.echo("TODO: implement in docsearch.serving")


if __name__ == "__main__":
    app()
