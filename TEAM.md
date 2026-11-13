# Team

ECE-GY 9143 High Performance Machine Learning, Fall 2026: *Document Search on a Low-Cost GPU with
Quantized LoRA*. Replace every `CHANGE_ME` at the kickoff (task T04), and keep the handles here
and in [.github/CODEOWNERS](.github/CODEOWNERS) the same.

- **Team name:** CHANGE_ME
- **Weekly meeting:** CHANGE_ME (day, time, and room or video link); notes in
  [docs/meetings/](docs/meetings/README.md)
- **Chat:** CHANGE_ME (for quick questions; decisions go in pull requests,
  [decision records](docs/decisions.md) or meeting notes)

## Members

| Name | GitHub handle | Role | Owns | Backup for |
| --- | --- | --- | --- | --- |
| Harsh Kumar Sah | `@CHANGE_ME_member1` | CHANGE_ME, e.g. retrieval, evaluation and L4 performance | Data, retrieval, evaluation, serving and benchmarks | Reranking, training |
| Lowell Camp | `@CHANGE_ME_member2` | CHANGE_ME, e.g. modeling and training | Reranking, training | Data, retrieval, evaluation, serving and benchmarks |

Owning an area means reviewing its pull requests (CODEOWNERS asks the owner and the backup
automatically), keeping its code, configs and tests consistent, and knowing its open tasks. It
doesn't reserve the work: anyone can claim any task on the [board](TASKS.md).

## Ownership areas

A proposed split of `src/docsearch` and the files around each part. Confirm or change it at the
kickoff, then update CODEOWNERS to match.

| Area | Paths | Owner | Backup | Milestones |
| --- | --- | --- | --- | --- |
| Data | `src/docsearch/data/`, `configs/datasets/` | `@CHANGE_ME_member1` | `@CHANGE_ME_member2` | M1, M6 |
| Retrieval (BM25) | `src/docsearch/retrieval/`, `scripts/retrieve_bm25.py` | `@CHANGE_ME_member1` | `@CHANGE_ME_member2` | M1, M6 |
| Evaluation | `src/docsearch/evaluation/`, `scripts/evaluate.py` | `@CHANGE_ME_member1` | `@CHANGE_ME_member2` | M1, M3 |
| Reranking | `src/docsearch/reranking/`, `scripts/rerank.py`, `configs/models/` | `@CHANGE_ME_member2` | `@CHANGE_ME_member1` | M2, M3 |
| Training | `src/docsearch/training/`, `scripts/train.py`, `configs/training/`, `slurm/train_a100.sbatch` | `@CHANGE_ME_member2` | `@CHANGE_ME_member1` | M2, M6 |
| Serving and benchmarks | `src/docsearch/serving/`, `scripts/benchmark.py`, `configs/benchmark/`, `slurm/bench_l4.sbatch` | `@CHANGE_ME_member1` | `@CHANGE_ME_member2` | M4, M5 |
| Everything else | `docs/`, `tests/`, `.github/`, `TASKS.md` and the rest | Whole team | — | M0, M7 |

## Responsibilities

| Responsibility | Who | What it involves |
| --- | --- | --- |
| Repo admin | CHANGE_ME | The GitHub repo: invitations, labels and settings (T03) |
| Board keeper | CHANGE_ME | Due dates set in TASKS.md; stale `In Progress` tasks raised at the weekly meeting |
| HPC contact | CHANGE_ME | The Slurm account and GPU hours, /scratch quotas, and `docs/hpc_guide.md` |
| Meeting notes | Rotates | The note in `docs/meetings/`; action items become tasks on the board |
| Report editor | CHANGE_ME | Structure and final pass of the report and slides (M7) |

## Joining the team

1. Accept the GitHub invitation and add your name, handle and role above and in
   [.github/CODEOWNERS](.github/CODEOWNERS) (T04).
2. Read [CONTRIBUTING.md](CONTRIBUTING.md) and set up the repo locally (`make install`).
3. Get NYU Torch access and set up the cluster environment with
   [docs/hpc_guide.md](docs/hpc_guide.md) (T05, T06).
4. Claim a `Todo` task on the [board](TASKS.md) whose dependencies are `Done`.

## Changing this page

Changes to members, roles or ownership go through a pull request on a `docs/` branch, with the
matching change to `.github/CODEOWNERS` in the same pull request, and are agreed at the weekly
meeting.