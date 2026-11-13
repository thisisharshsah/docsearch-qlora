"""Fine-tune a Qwen3 reranker with LoRA or QLoRA on BM25 hard negatives."""

from pathlib import Path
from typing import Annotated

import typer
import yaml

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    model: Annotated[Path, typer.Option(help="Model config, e.g. configs/models/qwen3_1.7b.yaml")],
    training: Annotated[
        Path, typer.Option(help="Training config, e.g. configs/training/qlora.yaml")
    ],
    dataset: Annotated[Path, typer.Option(help="Dataset config for training data")] = Path(
        "configs/datasets/fiqa.yaml"
    ),
) -> None:
    """Train LoRA adapters and save them to the configured output directory."""
    model_cfg = yaml.safe_load(model.read_text())
    train_cfg = yaml.safe_load(training.read_text())
    data_cfg = yaml.safe_load(dataset.read_text())
    typer.echo(
        f"[train] model={model_cfg['name']} method={train_cfg['method']} "
        f"dataset={data_cfg['name']} out={train_cfg['logging']['output_dir']}"
    )
    typer.echo("TODO: implement in docsearch.training")


if __name__ == "__main__":
    app()
