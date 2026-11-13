"""Rerank BM25 candidates with a (Q)LoRA-adapted Qwen3 model."""

from pathlib import Path
from typing import Annotated

import typer
import yaml

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    dataset: Annotated[Path, typer.Option(help="Dataset config, e.g. configs/datasets/fiqa.yaml")],
    model: Annotated[Path, typer.Option(help="Model config, e.g. configs/models/qwen3_1.7b.yaml")],
    adapter: Annotated[
        str, typer.Option(help="Adapter path (defaults to the model config's adapter_path)")
    ] = "",
) -> None:
    """Score each (query, candidate) pair and write a reranked TREC run file."""
    data_cfg = yaml.safe_load(dataset.read_text())
    model_cfg = yaml.safe_load(model.read_text())
    adapter_path = adapter or model_cfg["inference"]["adapter_path"]
    typer.echo(
        f"[rerank] dataset={data_cfg['name']} model={model_cfg['name']} adapter={adapter_path}"
    )
    typer.echo("TODO: implement in docsearch.reranking")


if __name__ == "__main__":
    app()
