# Orrery

Orrery simulates a frontier AI lab on one machine: a hardware fleet, a Slurm-style scheduler, training and serving, with tools that mirror the ones lab engineers use.

It is at an early stage: the shared types and the interfaces between its parts exist, but most parts are still stand-ins that return plausible, made-up numbers. [Architecture](docs/architecture.md) explains how it is built and what is implemented.

## Plan a training run

`orrery plan` shows how a training request would be completed and what it would cost. It runs nothing. Put a request in a file, `request.yaml`:

```yaml
target:
  preset: large-dense-multi-rack
```

and, with [uv](https://docs.astral.sh/uv/) installed, run this in a clone of the repository:

```sh
uv run orrery plan request.yaml
```

It prints every value of the job, with where it came from, then the estimated time, memory and cost, the rules it applied, and any it had to relax. For now it knows this one preset. Beside it, a request may set `nodes`, `accelerators_per_node` and `time_limit` under `target`, and `fidelity: modeled`. A quantity such as a time limit is written with its unit and where the number comes from, which is `assumed` for one you choose:

```yaml
target:
  preset: large-dense-multi-rack
  nodes: 16
  time_limit: {magnitude: 1400, unit: d, provenance: assumed}
```

## Run a job in the simulated lab

`orrery sbatch --wait` runs a training job in a simulated lab, from a Slurm-style batch script. Beside `request.yaml` above, put a `job.sh`:

```sh
#!/bin/bash
#SBATCH --nodes=16
#SBATCH --gpus-per-node=8
orrery job request.yaml
```

and run:

```sh
uv run orrery sbatch --wait job.sh
```

It shows the completed request, as `orrery plan` does, then asks you to accept the defaults the job uses and any rule it had to relax. Once you have, it runs the job, 1,342 simulated days in a few seconds, and leaves the lab's files in a new folder:

```
Lab folder: lab-1
Submitted batch job 1
Job 1 ended: COMPLETED
```

`orrery report` says what happened there, and writes the same as `report.json` in that folder. For now its numbers come from stand-ins, the ones marked `measured` too:

```sh
uv run orrery report lab-1
```

In a script, where nobody can answer, accept with `--accept-defaults` and `--accept-conflicts`. `--lab-dir` chooses the folder. `orrery sbatch --help` lists the exit codes.

## Development

Orrery uses uv and Python 3.13. It is developed on Linux (including WSL2 on Windows); the CPU and pure-Python parts also run natively on Windows.

```sh
uv sync
uv run ruff check
uv run ruff format --check
uv run pyright
uv run pytest -n auto
```

Tests marked `gpu` need a CUDA GPU and are skipped when none is available, so CI (Ubuntu and Windows runners, no GPU) skips them. Leave out `-n auto` to run them, so they do not share the GPU.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
