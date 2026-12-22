# Orrery

Orrery simulates a frontier AI lab on one machine: a hardware fleet, a Slurm-style scheduler, training and serving, with tools that mirror the ones lab engineers use.

It is at an early stage: the shared types and the interfaces between its parts exist, but most parts are still stand-ins that return plausible, made-up numbers. [Architecture](docs/architecture.md) explains how it is built, what is implemented, and how to run a job through the fake lab.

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
