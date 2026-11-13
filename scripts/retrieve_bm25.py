"""BM25 first-stage retrieval: index a corpus and write a TREC run file per split."""

import time
from pathlib import Path
from typing import Annotated

import typer
import yaml

from docsearch.data import load_beir
from docsearch.retrieval import NativeBM25, PyseriniBM25, write_trec_run

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    dataset: Annotated[Path, typer.Option(help="Dataset config, e.g. configs/datasets/fiqa.yaml")],
    split: Annotated[
        list[str] | None, typer.Option(help="Query split(s); repeat for several")
    ] = None,
    top_k: Annotated[int | None, typer.Option(help="Candidates per query")] = None,
    backend: Annotated[str | None, typer.Option(help="native | pyserini")] = None,
) -> None:
    """Build (or load) the BM25 index and retrieve the top-k documents per query."""
    cfg = yaml.safe_load(dataset.read_text())
    bm = cfg["bm25"]
    backend = backend or bm["backend"]
    k = top_k or bm["top_k"]
    splits = split or ["test"]
    data = load_beir(cfg["paths"]["raw"])
    typer.echo(f"[retrieve_bm25] {cfg['name']} {data.stats()} backend={backend} k={k}")

    if backend == "native":
        index_dir = Path(cfg["paths"]["bm25_index"]) / "native"
        if (index_dir / "meta.json").exists():
            retriever = NativeBM25.load(index_dir)
        else:
            t0 = time.perf_counter()
            docs = ((d.doc_id, d.contents) for d in data.corpus.values())
            retriever = NativeBM25.build(docs, k1=bm["k1"], b=bm["b"])
            retriever.save(index_dir)
            typer.echo(f"  indexed in {time.perf_counter() - t0:.1f}s -> {index_dir}")
    elif backend == "pyserini":
        retriever = PyseriniBM25(bm["pyserini_index"], k1=bm["k1"], b=bm["b"])
    else:
        raise typer.BadParameter(f"unknown backend {backend!r}")

    for s in splits:
        t0 = time.perf_counter()
        run = retriever.search(data.split_queries(s), k)
        out = Path(cfg["paths"]["runs"]) / f"bm25_{backend}_{s}.trec"
        write_trec_run(run, out, tag=f"bm25-{backend}")
        typer.echo(f"  {s}: {len(run)} queries in {time.perf_counter() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    app()
