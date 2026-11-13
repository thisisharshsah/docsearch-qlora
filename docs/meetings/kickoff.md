# Kickoff

- **Date:** CHANGE_ME
- **Attendees:** Harsh Kumar Sah, Lowell Camp
- **Notes by:** CHANGE_ME
- **Goal:** agree on how the team works, who owns what and the first tasks, so the work can start
  the same week.

The agenda is ready. Fill in the decisions and action items during the meeting, then commit the
note as described in [README.md](README.md).

## Agenda

1. **Project.** The proposal's goal: come within 1 nDCG@10 point of RankLLaMA-13B with a Qwen3
   reranker and one LoRA adapter on one 24 GB L4, KV cache included, and beat BM25. FiQA end to
   end first, then SciFact and ACORD.
2. **Workflow.** [CONTRIBUTING.md](../../CONTRIBUTING.md): claim a task with a board commit; one
   branch and one pull request per task; Conventional Commits; one approving review; every pull
   request updates `TASKS.md` and `CHANGELOG.md`.
3. **Roles and ownership.** Confirm or change the proposed split of `src/docsearch` in
   [TEAM.md](../../TEAM.md); fill in names and GitHub handles there and in `.github/CODEOWNERS`
   (T04).
4. **Stack.** Accept or amend [ADR 0001](../decisions.md#0001-stack-choices).
5. **Dates.** Due dates for every task in [TASKS.md](../../TASKS.md), from the course schedule:
   checkpoints, the final report and the presentation.
6. **NYU HPC.** Torch accounts, the project's Slurm account and GPU hours, and which A100 and L4
   partitions to use (T05 to T07).
7. **First tasks.** Claim the tasks that can start now: T03, T05, T08 and T12.
8. **Meetings.** Day, time and place of the weekly meeting; note taking rotates.

## Decisions

| # | Topic | Decision |
| --- | --- | --- |
| 1 | Workflow (CONTRIBUTING.md) | |
| 2 | Ownership split (TEAM.md, CODEOWNERS) | |
| 3 | Stack (ADR 0001) | |
| 4 | Weekly meeting | |

## Action items

| Action | Owner | Due | Task |
| --- | --- | --- | --- |
| Publish the repo privately on GitHub and invite every member | CHANGE_ME | CHANGE_ME | T03 |
| Fill in TEAM.md and CODEOWNERS, and set the due dates on the board | CHANGE_ME | CHANGE_ME | T04 |
| NYU Torch access for every member, and the project's Slurm account | CHANGE_ME | CHANGE_ME | T05 |
| Set ADR 0001 to Accepted, with any changes agreed | CHANGE_ME | CHANGE_ME | — |
| Claim the first tasks on the board | Everyone | CHANGE_ME | T08, T12 |

## Next meeting

CHANGE_ME