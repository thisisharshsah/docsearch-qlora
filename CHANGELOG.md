# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Every pull request adds a
line under Unreleased; a release moves those lines under a new version heading.

## [Unreleased]

### Added

- Team workflow: task board (`TASKS.md`), contributing guide, pull request template, task, bug and
  experiment issue forms, `CODEOWNERS`, team page (`TEAM.md`), experiment log
  (`docs/experiments.md`), decision records (`docs/decisions.md`, ADR 0001: stack choices) and
  meeting notes (`docs/meetings/`) (T02).
- "How to claim a task" section in `TASKS.md`, and a guide to updating `TASKS.md` and
  `CHANGELOG.md` in `CONTRIBUTING.md` (T02).

### Changed

- Task IDs are now `T01`–`T35` instead of `M0-1` style, and statuses are `Todo`, `In Progress`,
  `In Review` and `Done`; branches are named like `feat/T10-bm25-fiqa` (T02).
- `TEAM.md` moved to the repo root and the pull request template to
  `.github/pull_request_template.md` (T02).
- Project scaffold: `docsearch` package (data, retrieval, reranking, training, evaluation,
  serving), YAML configs, CLI scripts, NYU HPC Slurm templates for A100 training and L4
  benchmarks, and CI running ruff and pytest.