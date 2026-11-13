<!--
Title: like a commit, with the task ID, e.g. "feat(retrieval): BM25 top-100 runs for FiQA (T10)".
One pull request per task, from a branch such as feat/T10-bm25-fiqa; see CONTRIBUTING.md.
Open it as a draft; mark it ready once the task is In Review on the board.
-->

## Task

- Task ID: T
- Closes #

## What changed

<!-- What and why, in a few lines. Point the reviewer at anything to look at first. -->

## How it was checked

<!-- Commands and what they showed: make lint, make test, a smoke run. For cluster runs, the Slurm job ID, GPU and commit. -->

## Results

<!-- Experiments only: link the run notes in docs/experiments/runs/ and paste the rows added to docs/experiments.md. Otherwise delete this section. -->

## Checklist

- [ ] Branch is `feat/`, `fix/`, `exp/` or `docs/` plus the task ID (e.g. `feat/T10-bm25-fiqa`); commits follow Conventional Commits
- [ ] `make lint` and `make test` pass, and CI is green
- [ ] `TASKS.md`: the row reads `In Review` on `main` and `Done` in this pull request; new tasks added if any
- [ ] `CHANGELOG.md`: one line under `[Unreleased]`, ending with the task ID
- [ ] Settings are in `configs/`, not hard-coded
- [ ] Experiments: run notes and log rows added; every number traces to configs, a commit and a job ID
- [ ] Decisions that are hard to undo are recorded in `docs/decisions.md`
- [ ] No data, checkpoints, results, logs, `.env` or tokens committed