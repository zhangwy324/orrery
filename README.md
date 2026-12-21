# Orrery

Orrery simulates a frontier AI lab on one machine: a hardware fleet, a Slurm-style scheduler, training and serving, with tools that mirror the ones lab engineers use.

It is at an early stage: the shared types, the interfaces between its parts and working fakes of them exist; the parts themselves and the command line do not yet. [Architecture](docs/architecture.md) explains how it is built, what is implemented, and how to run a job through the fake lab.

## Development

Orrery uses [uv](https://docs.astral.sh/uv/) and Python 3.13. It is developed on Linux (including WSL2 on Windows); the CPU and pure-Python parts also run natively on Windows.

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
