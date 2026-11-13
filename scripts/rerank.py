"""Rerank BM25 candidates with a Qwen3 yes/no reranker (zero-shot or with a LoRA adapter)."""

import json
import platform
import subprocess
from pathlib import Path
from typing import Annotated

import typer
import yaml

from docsearch.data import load_beir
from docsearch.evaluation import evaluate
from docsearch.reranking import RelevancePrompt, RerankStats, YesNoReranker, load_model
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


@app.command()
def main(
    dataset: Annotated[Path, typer.Option(help="Dataset config, e.g. configs/datasets/fiqa.yaml")],
    model: Annotated[Path, typer.Option(help="Model config, e.g. configs/models/qwen3_1.7b.yaml")],
    adapter: Annotated[
        str | None, typer.Option(help="LoRA adapter path; 'none' for zero-shot")
    ] = None,
    precision: Annotated[str, typer.Option(help="Base weights: bf16 | 8bit | 4bit")] = "bf16",
    split: Annotated[str, typer.Option(help="Query split")] = "test",
    candidates: Annotated[int, typer.Option(help="BM25 candidates reranked per query")] = 100,
    limit: Annotated[int | None, typer.Option(help="Only the first N queries (smoke runs)")] = None,
    batch_size: Annotated[int | None, typer.Option(help="Pairs per forward pass")] = None,
    bm25_run: Annotated[Path | None, typer.Option(help="BM25 run to rerank")] = None,
    tag: Annotated[
        str | None, typer.Option(help="Run name; default from model and precision")
    ] = None,
    memory_budget_gb: Annotated[
        float | None,
        typer.Option(help="Cap GPU memory (e.g. 24 to emulate an L4 on a larger GPU)"),
    ] = None,
) -> None:
    """Score each (query, candidate) pair, write the reranked TREC run, metrics and timings."""
    data_cfg = yaml.safe_load(dataset.read_text())
    model_cfg = yaml.safe_load(model.read_text())
    inf = model_cfg["inference"]
    adapter_path = None if adapter == "none" else adapter or inf.get("adapter_path")
    tag = tag or f"{model_cfg['name']}_{'zeroshot' if adapter_path is None else 'lora'}_{precision}"

    data = load_beir(data_cfg["paths"]["raw"], splits=(split,))
    runs_dir = Path(data_cfg["paths"]["runs"])
    bm25_run = bm25_run or runs_dir / f"bm25_{data_cfg['bm25']['backend']}_{split}.trec"
    cands = top_k(read_trec_run(bm25_run), candidates)
    qids = sorted(cands)[:limit] if limit else sorted(cands)
    cands = {q: cands[q] for q in qids}

    if memory_budget_gb:
        from docsearch.reranking import cap_gpu_memory

        cap_gpu_memory(memory_budget_gb)
    model_obj, tok = load_model(
        model_cfg["hf_model_id"],
        precision=precision,
        adapter=adapter_path,
        revision=model_cfg.get("revision", "main"),
        attn_implementation=model_cfg.get("attn_implementation"),
    )
    reranker = YesNoReranker(
        model_obj,
        tok,
        RelevancePrompt.from_configs(model_cfg, data_cfg),
        batch_size=batch_size or inf.get("batch_size", 32),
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
        "model": model_cfg["hf_model_id"],
        "adapter": adapter_path,
        "precision": precision,
        "candidates": candidates,
        "batch_size": reranker.batch_size,
        "memory_budget_gb": memory_budget_gb,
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


if __name__ == "__main__":
    app()
