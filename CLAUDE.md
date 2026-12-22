# CLAUDE.md

Orrery simulates a frontier AI lab on one machine: a hardware fleet, a Slurm-style scheduler, training and serving, with tools that mirror the ones lab engineers use. The package is `orrery-lab`; the command and import name are `orrery`.

## Layout

- `src/orrery/<box>/`: one package per box: `common`, `catalog`, `perf`, `execution`, `lab`, `results`, `interfaces`. A box's `__init__.py` is its public API; the modules under it are private to the box.
- `tests/test_import_layers.py` holds the box map: which box may import which. A box imports another only through its root package. Adding a box, or a dependency between boxes, means changing the map there. The top-level `orrery/__init__.py` imports no box.
- `tests/<box>/`: each box's tests. `tests/conftest.py` skips tests marked `gpu` when no CUDA GPU is available.
- `docs/architecture.md`: the overview for contributors. Update it in the same PR as the code it describes.
- `scripts/`: developer tools, not part of the package; on pytest's and pyright's path, tested in `tests/scripts/`.

## Commands

Python 3.13, managed with uv. Linux is the primary platform; native Windows covers the CPU and pure-Python parts. CI (`.github/workflows/ci.yml`, Ubuntu and Windows, no GPU) runs these checks (with `--locked`) on both, and its `checks` job passes only when both do:

```sh
uv sync --locked
uv run ruff check
uv run ruff format --check
uv run pyright
uv run pytest -n auto
```

`-n auto` runs the tests in parallel (pytest-xdist). It stays on the command line, not in pytest's `addopts`, because mutmut runs pytest in its own process.

Changes to GPU paths need a local `uv run pytest` on a CUDA machine as well, since CI skips `gpu` tests.

Mutation testing is local only (Linux or WSL), not in CI. `uv run python scripts/mutmut_changed.py` runs mutmut on the functions the branch changed against `origin/main` and lists the mutants no test killed, plus the changed code mutmut cannot mutate (outside functions, or decorated). A re-run tests only the mutants whose function or covering tests changed; after another change that could matter (a helper they use, `conftest.py`, a data file, a dependency), add `--retest`. After deleting or renaming a test file, delete `mutants/` instead. `uv run mutmut run` covers the whole package; `uv run mutmut show <mutant>` prints one mutant's diff. Mutmut is configured in `pyproject.toml` and writes `mutants/` (git-ignored).
