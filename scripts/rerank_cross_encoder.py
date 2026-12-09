"""Rerank BM25 candidates with a sentence-transformers cross-encoder baseline."""

import json
import platform
import re
import subprocess
from pathlib import Path
from typing import Annotated

import typer
import yaml

from docsearch.data import load_beir
from docsearch.evaluation import evaluate
from docsearch.reranking import CrossEncoderReranker, RerankStats, load_cross_encoder
from docsearch.retrieval import read_trec_run, top_k, write_trec_run

app = typer.Typer(add_completion=False, help=__doc__)


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _default_tag(model_id: str) -> str:
    name = model_id.rsplit("/", 1)[-1]
    return "ce_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


@app.command()
def main(
    dataset: Annotated[Path, typer.Option(help="Dataset config, e.g. configs/datasets/fiqa.yaml")],
    model: Annotated[
        str, typer.Option(help="Hugging Face cross-encoder model id")
    ] = "cross-encoder/ms-marco-MiniLM-L6-v2",
    split: Annotated[str, typer.Option(help="Query split")] = "test",
    candidates: Annotated[int, typer.Option(help="BM25 candidates reranked per query")] = 100,
    limit: Annotated[int | None, typer.Option(help="Only the first N queries (smoke runs)")] = None,
    batch_size: Annotated[int, typer.Option(help="Pairs per forward pass")] = 32,
    max_length: Annotated[int | None, typer.Option(help="Tokenizer max length")] = 512,
    device: Annotated[str | None, typer.Option(help="torch device, e.g. cuda or cpu")] = None,
    bm25_run: Annotated[Path | None, typer.Option(help="BM25 run to rerank")] = None,
    tag: Annotated[str | None, typer.Option(help="Run name; default derived from model id")] = None,
) -> None:
    """Score each (query, candidate) pair, write the reranked TREC run, metrics and timings."""
    data_cfg = yaml.safe_load(dataset.read_text())
    tag = tag or _default_tag(model)

    data = load_beir(data_cfg["paths"]["raw"], splits=(split,))
    runs_dir = Path(data_cfg["paths"]["runs"])
    bm25_run = bm25_run or runs_dir / f"bm25_{data_cfg['bm25']['backend']}_{split}.trec"
    cands = top_k(read_trec_run(bm25_run), candidates)
    qids = sorted(cands)[:limit] if limit else sorted(cands)
    cands = {q: cands[q] for q in qids}

    reranker = CrossEncoderReranker(
        load_cross_encoder(model, device=device, max_length=max_length),
        batch_size=batch_size,
    )
    corpus = {d.doc_id: d.contents for d in data.corpus.values()}
    warm = qids[: min(2, len(qids))]  # warm-up queries, excluded from timing
    reranker.rerank({q: cands[q] for q in warm}, data.queries, corpus)
    stats = RerankStats()
    run = reranker.rerank(cands, data.queries, corpus, stats)

    out = runs_dir / f"{tag}_{split}.trec"
    write_trec_run(run, out, tag=tag)
    qrels = {q: r for q, r in data.qrels[split].items() if q in cands}
    metrics = evaluate(run, qrels, data_cfg["metrics"])
    bm25_metrics = evaluate(read_trec_run(bm25_run), qrels, data_cfg["metrics"])
    record = {
        "tag": tag,
        "dataset": data_cfg["name"],
        "split": split,
        "model": model,
        "model_type": "cross_encoder",
        "candidates": candidates,
        "batch_size": batch_size,
        "max_length": max_length,
        "metrics": metrics,
        "bm25_metrics_same_queries": bm25_metrics,
        "timing": stats.summary(),
        "commit": _git_commit(),
        "host": platform.node(),
    }
    metrics_path = Path("results/metrics") / f"{data_cfg['name']}_{tag}_{split}.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(record, indent=2))
    typer.echo(json.dumps(record, indent=2))
    typer.echo(f"[rerank] run -> {out}")
    typer.echo(f"[rerank] metrics -> {metrics_path}")


if __name__ == "__main__":
    app()
