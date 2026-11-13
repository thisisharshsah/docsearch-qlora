# Contributing

How we work in this repo: claiming tasks, branches, commits, pull requests, reviews, the task board
and the changelog, and cluster jobs. The task board is [TASKS.md](TASKS.md). Members and the areas
they own are in [TEAM.md](TEAM.md).

## Ground rules

- Every piece of work is a row in [TASKS.md](TASKS.md). If it isn't there yet, add it at the end
  of its milestone with the next free ID (`T36`, `T37`, …).
- One task, one branch, one pull request, and at least one approving review before it merges.
- Code reaches `main` only through a reviewed pull request. The one exception is a **board
  commit**: a commit that changes only `TASKS.md`, to add a task, claim one or move yours to
  `In Review`.
- Every number in the report traces back to a logged run: configs, git commit and Slurm job (see
  [docs/experiments.md](docs/experiments.md)).
- Never commit data, checkpoints, results, Slurm logs, `.env` or tokens. `.gitignore` already
  keeps `data/`, `checkpoints/`, `results/`, `logs/` and `.env` out.

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
make install          # editable install with the dev extras, then pre-commit install
cp .env.example .env  # HF_TOKEN etc.; .env is gitignored
```

The full install pulls in torch, vLLM and Pyserini, which are meant for the Linux GPU nodes. On a
laptop, the tools CI uses are enough for linting and unit tests:
`pip install ruff pytest pyyaml typer pre-commit && pre-commit install`.

| Command | What it does |
| --- | --- |
| `make install` | `pip install -e ".[dev]"`, then `pre-commit install` |
| `make lint` | `ruff check` and `ruff format --check` on `src`, `scripts` and `tests`, as CI does |
| `make format` | `ruff format`, then `ruff check --fix` |
| `make test` | `pytest` on `tests/` |

The pre-commit hooks run on every commit: ruff with `--fix`, ruff format, trailing whitespace, end
of file, YAML syntax, files over 1 MB and private keys. When a hook changes a file, the commit
stops: `git add` the fixes and commit again. CI
([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs ruff and pytest on every pull request
and every push to `main`.

## Task lifecycle

| Status | Meaning | Set by |
| --- | --- | --- |
| `Todo` | Nobody has claimed it | Whoever adds the row |
| `In Progress` | Claimed; the owner is working on a branch | The owner, with a board commit |
| `In Review` | Its pull request is waiting for review | The owner, with a board commit |
| `Done` | Its pull request is merged | The task's own pull request |

1. **Pick** a `Todo` task whose *Depends on* tasks are all `Done`.
2. **Claim** it with a board commit: your GitHub handle in Owner and `In Progress` in Status. The
   first claim to reach `main` wins.
3. **Branch** from the updated `main` (names below), commit as you go and open a **draft pull
   request** early, so the others can follow the work.
4. **Ask for review** once `make lint` and `make test` pass:
   - board commit: Status `In Review`;
   - on your branch: `git pull --rebase origin main`, set your row to `Done`, add your line to
     `CHANGELOG.md`, then `git push --force-with-lease`;
   - mark the pull request ready for review and request a reviewer.
5. **Merge** after one approval with CI green: *Squash and merge*, then delete the branch. Your
   row on `main` now reads `Done`.

A board commit is quickest on github.com: open `TASKS.md`, edit your row and choose *Commit
directly to the `main` branch*. Locally, from a clean working tree:

```bash
git switch main && git pull --rebase
# edit your row in TASKS.md
git commit -am "docs(tasks): claim T10"    # or "docs(tasks): T10 to review"
git push
```

If the push is rejected, run `git pull --rebase` (keep both edits if `TASKS.md` conflicts) and
push again. If someone else claimed the same task first, it's theirs: pick another.

The issue forms (Issues > New issue) are for work that needs discussion before it starts:
**Task** proposes a new task, **Bug** reports something broken, **Experiment** plans a cluster
run. Link the issue from the pull request with `Closes #<number>`.

## Branches

`<prefix>/<task ID>-<short name>`, from an up-to-date `main`, with the short name in lowercase
words joined by hyphens:

| Prefix | For | Example |
| --- | --- | --- |
| `feat/` | New code, scripts or configs | `feat/T10-bm25-fiqa` |
| `fix/` | Bug fixes | `fix/T16-padding-scores` |
| `exp/` | Experiment runs, sweeps and benchmarks, with their run notes | `exp/T14-qlora-fiqa` |
| `docs/` | Documentation, decisions and the report | `docs/T33-final-report` |

A fix for a bug issue that has no task uses the issue number instead, `fix/issue-42-nan-scores`;
its pull request adds a `Fixed` line to `CHANGELOG.md` but no task row. Meeting notes use the
meeting date, `docs/meeting-2026-11-19`, and their pull requests change neither file.

## Commits

[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):
`<type>(<scope>): <summary>` in the imperative, at most 72 characters, with the task ID in
parentheses at the end of the summary.

- **Types:** `feat`, `fix`, `exp` (experiment runs and their logs), `docs`, `test`, `refactor`,
  `perf`, `build`, `ci`, `chore`.
- **Scopes:** `data`, `retrieval`, `reranking`, `training`, `evaluation`, `serving`, `configs`,
  `slurm`, `tasks`, `report`.
- **Breaking changes:** `!` after the scope, and a `BREAKING CHANGE:` footer.
- Small commits that each leave the tests passing; no "wip" or "fix typo" commits left in a pull
  request that is ready for review (they disappear with *Squash and merge* anyway).

```text
feat(retrieval): write BM25 top-100 runs in TREC format (T10)
fix(reranking): ignore padding when reading yes/no logits (T16)
exp(training): QLoRA Qwen3-1.7B on FiQA, 3 seeds (T14)
docs(tasks): claim T10
```

## Pull requests

- **One per task**, from its own branch, titled like a commit with the task ID:
  `feat(retrieval): BM25 top-100 runs for FiQA (T10)`. *Squash and merge* lands each task on
  `main` as one commit; keep the title as its message.
- **Starts as a draft**, and is marked ready once lint and tests pass and the task is `In Review`
  on the board.
- **Fills in the template** ([.github/pull_request_template.md](.github/pull_request_template.md)):
  task ID, what changed, how it was checked and, for experiments, the run notes and log rows.
- **Stays small:** a reviewer should get through it in half an hour. Split bigger work into more
  tasks.

## Reviews

- At least one approving review from another member before merging; nobody merges their own
  unreviewed work. GitHub requests reviewers from [.github/CODEOWNERS](.github/CODEOWNERS), which
  maps each `src/docsearch` area to its owner and backup.
- Review within one working day. Check that the task's acceptance criteria in `TASKS.md` are met,
  new code has tests, settings live in `configs/` rather than in code, every result traces to a
  run note, and nothing large or secret is committed.
- Use *Request changes* only for what must change before merging; put suggestions in comments.
- The author resolves each comment with a commit or a reply; the reviewer re-reviews after
  changes are pushed.

## Updating TASKS.md and CHANGELOG.md

**TASKS.md** changes in two ways:

- **Board commits** straight to `main`: add a task (next free ID, `Todo`, `Unassigned`), claim one
  (`In Progress`, your handle) or ask for review (`In Review`). Nothing else goes in a board
  commit.
- **The task's own pull request**: its row goes to `Done`, plus any new tasks the work turned up.
  Never renumber or delete a row; a dropped task stays with `Done` and "dropped: <reason>" in its
  acceptance criteria.

**CHANGELOG.md** ([Keep a Changelog](https://keepachangelog.com/en/1.1.0/)) gets one line per pull
request under `## [Unreleased]`, in `Added`, `Changed`, `Fixed` or `Removed`, ending with the task
ID:

```markdown
### Added

- BM25 top-100 runs for FiQA train, dev and test (T10).
```

Board commits and meeting notes don't touch the changelog. A release (T35) moves the Unreleased
lines under a version heading such as `## [1.0.0] - 2026-12-15` and tags the commit.

## Cluster jobs on NYU Torch

Set up once with [docs/hpc_guide.md](docs/hpc_guide.md): the venv, the Hugging Face cache and
`data/`, `checkpoints/` and `results/` all live on `/scratch`.

- Submit from the repo root with the templates in [slurm/](slurm/): `slurm/train_a100.sbatch`
  trains on one A100 and `slurm/bench_l4.sbatch` measures latency and memory on one 24 GB L4.
  Change configs with `--export`, not by editing a template:

  ```bash
  sbatch --export=ALL,TRAIN_CFG=configs/training/qlora.yaml slurm/train_a100.sbatch
  sbatch --export=ALL,BENCH_CFG=configs/benchmark/latency.yaml slurm/bench_l4.sbatch
  ```

- Personal settings go on the command line, not into the templates:
  `sbatch --mail-user=<netid>@nyu.edu slurm/train_a100.sbatch`.
- Run from a clean, pushed commit on your `exp/` branch, with any new config committed first, so
  the commit in the log reproduces the run.
- Logs go to `logs/<job name>-<job ID>.out` (gitignored). Put the job ID, node, GPU and commit in
  the run note, and add a row to [docs/experiments.md](docs/experiments.md).
- Latency and memory numbers come only from `slurm/bench_l4.sbatch`, which takes the whole node.
  Debug in a short interactive GPU session (`srun ... --pty bash`, see the guide), never on a
  login node.

## Where things go

| What | Where |
| --- | --- |
| Tasks, owners and status | [TASKS.md](TASKS.md) |
| Members, roles and ownership areas | [TEAM.md](TEAM.md) and [.github/CODEOWNERS](.github/CODEOWNERS) |
| Experiment results log | [docs/experiments.md](docs/experiments.md) |
| Experiment plans and run notes | [docs/experiments/](docs/experiments/README.md) |
| Decisions that are hard to undo: models, libraries, metrics, protocol | [docs/decisions.md](docs/decisions.md) |
| Meeting notes | [docs/meetings/](docs/meetings/README.md) |
| Notable changes per pull request | [CHANGELOG.md](CHANGELOG.md) |