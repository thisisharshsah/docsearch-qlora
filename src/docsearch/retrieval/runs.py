"""Read and write TREC run files: ``qid Q0 docid rank score tag``."""

from __future__ import annotations

from pathlib import Path

Run = dict[str, dict[str, float]]


def write_trec_run(run: Run, path: str | Path, tag: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for qid in sorted(run):
            ranked = sorted(run[qid].items(), key=lambda kv: (-kv[1], kv[0]))
            for rank, (did, score) in enumerate(ranked, start=1):
                f.write(f"{qid} Q0 {did} {rank} {score:.6f} {tag}\n")


def read_trec_run(path: str | Path) -> Run:
    run: Run = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 6:
                run.setdefault(parts[0], {})[parts[2]] = float(parts[4])
    return run


def top_k(run: Run, k: int) -> dict[str, list[str]]:
    """Doc IDs per query, best first, cut at ``k``."""
    return {
        qid: [d for d, _ in sorted(docs.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
        for qid, docs in run.items()
    }
