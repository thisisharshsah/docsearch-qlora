# Experiments

Every training, evaluation, profiling and benchmark run is planned, run and logged the same way,
so each number in the report traces back to the configs, commit and Slurm job that produced it.
What we compare, with which metrics, seeds and tests, is in the
[experiment protocol](../experiment_protocol.md).

| File | What it is |
| --- | --- |
| [run_template.md](run_template.md) | Template for a run note |
| `runs/<run ID>.md` | One run note per run, or per sweep of related runs |
| [../experiments.md](../experiments.md) | The experiment log: one row per finished run; the report's tables are built from it |

## Run IDs

`YYYY-MM-DD-<task ID>-<short name>`, for example `2026-11-20-T14-qlora-fiqa`. The same ID names
the run note, the `results/<run ID>/` folder and the log row. Runs within a sweep add a suffix:
`-s1`, `-s2` for seeds, `-r16` for a LoRA rank.

## Running one

1. **Plan.** Start a run note from the template and fill in the
   question, setup and command:
   `mkdir -p docs/experiments/runs && cp docs/experiments/run_template.md docs/experiments/runs/<run ID>.md`.
   For a long or expensive run, open an *Experiment* issue first so the others can comment.
2. **Commit and push** the run note and any new config before submitting, so the commit recorded
   in the note reproduces the run. Change settings in `configs/` or with `--export`, not in code.
3. **Submit** with the templates in `slurm/` (see the [HPC guide](../hpc_guide.md)): training on
   an A100 with `slurm/train_a100.sbatch`, latency and memory on an L4 with
   `slurm/bench_l4.sbatch`. Note the job ID.
4. **Keep outputs in the repo:** copy the metrics JSON, the dev or test run file and the Slurm log
   from /scratch into `results/` and `logs/`, and commit them with the run note.
5. **Record** the results in the run note, add a row to [the log](../experiments.md) and push. Failed runs get a row too, with the reason in the note.

## Rules

- Every reranker scores the same BM25 top 100 per query, and every system is scored by the same
  evaluation code in `src/docsearch/evaluation`.
- Trained models: report the mean ± standard deviation over 3 seeds.
- Latency and memory come only from `slurm/bench_l4.sbatch` on an L4, after warm-up, on a fixed
  query set.
- Every row names the GPU, configs, commit and Slurm job ID.
- Never change a logged number. If a run turns out wrong, strike its row through, say why in its
  note and log the corrected run as a new row.