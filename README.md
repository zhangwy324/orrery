# Orrery

Orrery simulates a frontier AI lab on one machine: a hardware fleet, a Slurm-style scheduler, training and serving, with tools that mirror the ones lab engineers use.

It is at an early stage: the package skeleton exists, the features do not yet.

## Development

Orrery uses [uv](https://docs.astral.sh/uv/) and Python 3.13.

```sh
uv sync
uv run ruff check
uv run ruff format --check
uv run pyright
uv run pytest
```

Tests marked `gpu` need a CUDA GPU and are skipped when none is available, so CI (which has no GPU) skips them.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
