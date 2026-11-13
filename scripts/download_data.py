"""Download, verify and extract a dataset into data/raw (idempotent)."""

from pathlib import Path
from typing import Annotated

import typer
import yaml

from docsearch.data.download import prepare

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    dataset: Annotated[Path, typer.Option(help="Dataset config, e.g. configs/datasets/fiqa.yaml")],
    force: Annotated[bool, typer.Option(help="Re-download even if verified data exists")] = False,
) -> None:
    cfg = yaml.safe_load(dataset.read_text())
    raw = prepare(cfg, force=force)
    typer.echo(f"[download_data] {cfg['name']}: verified -> {raw}")


if __name__ == "__main__":
    app()
