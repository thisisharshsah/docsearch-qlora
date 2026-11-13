"""Fine-tune the Qwen3 yes/no reranker with QLoRA (4-bit base) or LoRA (bf16 base) (T13 to T15)."""

import json
import platform
import subprocess
import time
from pathlib import Path
from typing import Annotated

import typer
import yaml

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def main(
    model: Annotated[Path, typer.Option(help="Model config")] = Path(
        "configs/models/qwen3_1.7b.yaml"
    ),
    training: Annotated[Path, typer.Option(help="Training config")] = Path(
        "configs/training/qlora.yaml"
    ),
    dataset: Annotated[Path, typer.Option(help="Dataset config")] = Path(
        "configs/datasets/fiqa.yaml"
    ),
    seed: Annotated[int | None, typer.Option(help="Default: the training config's seed")] = None,
    smoke: Annotated[
        bool, typer.Option(help="Short run set by the config's smoke section")
    ] = False,
) -> None:
    """Train a LoRA adapter, save it, then rerank BM25 dev candidates with it."""
    import peft
    import torch
    import transformers

    from docsearch.data import load_beir
    from docsearch.evaluation import evaluate
    from docsearch.reranking import RelevancePrompt, RerankStats, YesNoReranker
    from docsearch.retrieval import read_trec_run, top_k
    from docsearch.training import GroupCollator, group_size, read_groups
    from docsearch.training.trainer import (
        RerankerTrainer,
        build_model,
        peak_memory_gb,
        training_arguments,
    )

    model_cfg, train_cfg, data_cfg = (
        yaml.safe_load(p.read_text()) for p in (model, training, dataset)
    )
    seed = train_cfg["seed"] if seed is None else seed
    short = train_cfg["smoke"] if smoke else {}
    ev = train_cfg["eval"]
    out_dir = Path(train_cfg["logging"]["output_dir"]) / ("smoke" if smoke else f"seed{seed}")
    runs = Path(data_cfg["paths"]["runs"])
    dev_run = runs / f"bm25_{data_cfg['bm25']['backend']}_{ev['split']}.trec"
    if not dev_run.exists():  # fail now rather than after hours of training
        raise typer.BadParameter(
            f"{dev_run} missing: scripts/retrieve_bm25.py --split {ev['split']}"
        )

    transformers.set_seed(seed)
    groups = read_groups(data_cfg["paths"]["training"], limit=short.get("groups"))
    model_obj, tok = build_model(model_cfg, train_cfg)
    prompt = RelevancePrompt.from_configs(model_cfg, data_cfg)
    yes_id, no_id = prompt.answer_ids(tok)
    trainer = RerankerTrainer(
        model=model_obj,
        args=training_arguments(train_cfg, out_dir, seed, max_steps=short.get("max_steps")),
        train_dataset=groups,
        data_collator=GroupCollator(tok, prompt),
        processing_class=tok,
        yes_id=yes_id,
        no_id=no_id,
        group_size=group_size(groups),
    )
    t0 = time.perf_counter()
    result = trainer.train()
    train_seconds = time.perf_counter() - t0
    trainer.save_model(str(out_dir))  # adapter weights, adapter config and tokenizer
    memory = peak_memory_gb()

    data = load_beir(data_cfg["paths"]["raw"], splits=(ev["split"],))
    cands = top_k(read_trec_run(dev_run), ev["candidates"])
    qids = sorted(cands)[: short.get("eval_queries")]
    model_obj.eval()
    reranker = YesNoReranker(model_obj, tok, prompt, batch_size=ev["batch_size"])
    corpus = {d.doc_id: d.contents for d in data.corpus.values()}
    stats = RerankStats()
    run = reranker.rerank({q: cands[q] for q in qids}, data.queries, corpus, stats)
    qrels = {q: r for q, r in data.qrels[ev["split"]].items() if q in run}

    info = {
        "method": train_cfg["method"],
        "seed": seed,
        "smoke": smoke,
        "groups": len(groups),
        "steps": result.global_step,
        "train_loss": round(result.training_loss, 4),
        "train_seconds": round(train_seconds, 1),
        **memory,
        "dev": {
            "split": ev["split"],
            "queries": len(qids),
            "candidates": ev["candidates"],
            "metrics": evaluate(run, qrels, data_cfg["metrics"]),
            "bm25_metrics": evaluate(read_trec_run(dev_run), qrels, data_cfg["metrics"]),
            "timing": stats.summary(),
        },
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "host": platform.node(),
        "commit": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
        or "unknown",
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "configs": {"model": model_cfg, "training": train_cfg, "dataset": data_cfg},
        "log_history": trainer.state.log_history,
    }
    (out_dir / "run_info.json").write_text(json.dumps(info, indent=2))
    summary = {k: v for k, v in info.items() if k not in ("configs", "log_history")}
    typer.echo(json.dumps(summary, indent=2))
    typer.echo(f"[train] adapter and run_info.json in {out_dir}")


if __name__ == "__main__":
    app()
