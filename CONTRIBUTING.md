# Contributing

There are two of us, each working in our own area ([TEAM.md](TEAM.md)), so we commit straight to
`main` and keep it working. The task board is [TASKS.md](TASKS.md).

## Setup

See the [README](README.md#setup).

## Day to day

1. `git pull --rebase` before you start.
2. Commit small changes that each leave `make lint test` passing.
3. `git pull --rebase`, then `git push`. If the rebase stops on a conflict, fix the file, `git add`
   it and `git rebase --continue`. Never force-push `main`.
4. CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs lint and tests on every push. If
   it fails on your commit, fixing it comes first.
5. Want a review before something lands? Push a branch and open a pull request instead.

## Commits

[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/), ending with the task ID:

```text
feat(retrieval): write BM25 top-100 runs in TREC format (T10)
fix(reranking): rank by log-odds of yes (T16)
exp(training): QLoRA Qwen3-1.7B on FiQA, 3 seeds (T14)
```

Types: `feat`, `fix`, `exp` (runs and their logs), `docs`, `test`, `refactor`, `chore`.

## Board and changelog

- **TASKS.md:** put your handle and `In Progress` on a task when you start it, and `Done` once its
  acceptance criteria hold, in the same commit as the work. New tasks go at the end of their
  milestone with the next free ID.
- **CHANGELOG.md:** one line under `## [Unreleased]` per notable change, in `Added`, `Changed`,
  `Fixed` or `Removed`, ending with the task ID.

## Experiments and cluster jobs

- Set up the cluster and submit jobs as in [docs/hpc_guide.md](docs/hpc_guide.md). Change
  settings in `configs/` or with `sbatch --export`, not in the templates.
- Push before you submit, so the commit recorded with the run reproduces it.
- Every finished run, failed ones too, gets a row in [docs/experiments.md](docs/experiments.md)
  with its configs, commit and Slurm job ID; [docs/experiments/README.md](docs/experiments/README.md)
  covers run notes.
- Latency and memory numbers come only from `slurm/bench_l4.sbatch`.
- Commit every run's outputs with its run note: `results/metrics/*.json`, the dev and test run
  files in `results/runs/` and the Slurm log in `logs/`. Never commit data, training groups,
  checkpoints, `.env` or tokens; `.gitignore` keeps them out, and the scripts rebuild them.

## Where things go

| What | Where |
| --- | --- |
| Tasks, owners and status | [TASKS.md](TASKS.md) |
| Members and ownership areas | [TEAM.md](TEAM.md) |
| Experiment log and run notes | [docs/experiments.md](docs/experiments.md), [docs/experiments/](docs/experiments/README.md) |
| Decisions that are hard to undo | [docs/decisions.md](docs/decisions.md) |
| Meeting notes | [docs/meetings/](docs/meetings/README.md) |
| Notable changes | [CHANGELOG.md](CHANGELOG.md) |
