"""Checks every import in ``src/orrery`` against the box map below.

Each module belongs to a box: the first package under ``orrery``. Within a box, anything
goes. Across boxes, the map must list the edge, and the import must name the other box's
``__init__`` (``orrery.perf``), not a submodule (``orrery.perf.trace``). ``orrery.common``
may not use torch. The top-level ``orrery/__init__.py`` imports no box, since every box
import runs it first. Imports are read from the source with ``ast``, so ones inside
functions or under ``if TYPE_CHECKING:`` count too; dynamic imports are not seen.
"""

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT_PACKAGE = "orrery"
SRC = Path(__file__).resolve().parents[1] / "src"

# Which other boxes each box may import. Every box may import `common`.
BOX_MAP: dict[str, frozenset[str]] = {
    "common": frozenset(),
    "catalog": frozenset({"common"}),
    "perf": frozenset({"common"}),
    "execution": frozenset({"common"}),
    "results": frozenset({"common"}),
    "lab": frozenset({"common", "catalog", "perf", "execution", "results"}),
    "interfaces": frozenset({"common", "lab", "results"}),
}

# Top-level third-party packages a box may not import.
FORBIDDEN_THIRD_PARTY: dict[str, frozenset[str]] = {
    "common": frozenset({"torch"}),
}


@dataclass(frozen=True)
class _Import:
    module: str | None  # None: a relative import reaching above the top-level package
    line: int


def _module_name(src: Path, path: Path) -> str:
    parts = list(path.relative_to(src).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imports(tree: ast.Module, module: str, is_package: bool, known: set[str]) -> list[_Import]:
    """Every module an AST imports, as absolute names.

    ``from X import name`` counts as importing ``X.name`` when that is a module in the tree.
    """
    package = module if is_package else module.rpartition(".")[0]
    found: list[_Import] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(_Import(alias.name, node.lineno) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package.split(".")
                if node.level > len(base):
                    found.append(_Import(None, node.lineno))
                    continue
                base = base[: len(base) - (node.level - 1)]
                parent = ".".join([*base, node.module] if node.module else base)
            else:
                parent = node.module or ""
            for alias in node.names:
                child = f"{parent}.{alias.name}"
                found.append(_Import(child if child in known else parent, node.lineno))
    return found


def check_imports(src: Path) -> list[str]:
    """Return one message per import under ``src/orrery`` that breaks the box map."""
    files = sorted((src / ROOT_PACKAGE).rglob("*.py"))
    modules = [_module_name(src, path).split(".") for path in files]
    # Every package prefix too, so a folder without an __init__.py counts as a module.
    known = {".".join(parts[:i]) for parts in modules for i in range(1, len(parts) + 1)}
    violations: list[str] = []
    for path in files:
        module = _module_name(src, path)
        where = path.relative_to(src).as_posix()
        parts = module.split(".")
        if len(parts) == 1:
            box = None
        elif parts[1] in BOX_MAP:
            box = parts[1]
        else:
            violations.append(f"{where}: {module} is in no box of the box map")
            continue
        tree = ast.parse(path.read_bytes(), filename=str(path))  # bytes: BOM-safe
        for imp in _imports(tree, module, path.name == "__init__.py", known):
            message = _check(box, imp.module)
            if message:
                violations.append(f"{where}:{imp.line}: {message}")
    return violations


def _check(box: str | None, target: str | None) -> str | None:
    """Why ``box`` (None for the top-level package) may not import ``target``, if it may not."""
    if target is None:
        return f"relative import above the top-level {ROOT_PACKAGE}"
    parts = target.split(".")
    if parts[0] != ROOT_PACKAGE:
        if box is not None and parts[0] in FORBIDDEN_THIRD_PARTY.get(box, frozenset()):
            return f"{box} may not import {parts[0]}"
        return None
    if len(parts) == 1:
        return None if box is None else f"{box} may not import the top-level {ROOT_PACKAGE}"
    if box is None:
        return f"the top-level {ROOT_PACKAGE} may not import {target}"
    target_box = parts[1]
    if target_box == box:
        return None
    if target_box not in BOX_MAP:
        return f"{target} is in no box of the box map"
    if target_box not in BOX_MAP[box]:
        return f"{box} may not import {target_box}"
    if len(parts) > 2:
        return f"{target} is private to {target_box}; import {ROOT_PACKAGE}.{target_box}"
    return None


def test_source_tree_follows_the_box_map() -> None:
    assert check_imports(SRC) == []


def test_every_box_in_the_box_map_has_a_package() -> None:
    assert {p.parent.name for p in (SRC / ROOT_PACKAGE).glob("*/__init__.py")} == set(BOX_MAP)


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    """Write a source tree with every box's package, plus ``files`` (path: source)."""
    for box in BOX_MAP:
        (tmp_path / ROOT_PACKAGE / box).mkdir(parents=True, exist_ok=True)
        (tmp_path / ROOT_PACKAGE / box / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / ROOT_PACKAGE / "__init__.py").write_text("", encoding="utf-8")
    for rel, source in files.items():
        path = tmp_path / ROOT_PACKAGE / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    return tmp_path


PRIVATE_PERF_MODULE = {"perf/trace.py": "VALUE = 1\n"}
TYPE_CHECKING_IMPORT_OF_LAB = (
    "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import orrery.lab\n"
)


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        pytest.param(
            {"catalog/__init__.py": "import orrery.perf\n"},
            "catalog may not import perf",
            id="sibling-box",
        ),
        pytest.param(
            {"perf/__init__.py": "from orrery import lab\n"},
            "perf may not import lab",
            id="upward",
        ),
        pytest.param(
            {"interfaces/cli.py": "from orrery.catalog import Catalog\n"},
            "interfaces may not import catalog",
            id="skipping-a-layer",
        ),
        pytest.param(
            {"common/core.py": "import orrery.results\n"},
            "common may not import results",
            id="common-importing-a-box",
        ),
        pytest.param(
            {"catalog/presets.py": "from ..perf import x\n"},
            "catalog may not import perf",
            id="relative-across-boxes",
        ),
        pytest.param(
            {**PRIVATE_PERF_MODULE, "lab/__init__.py": "import orrery.perf.trace\n"},
            "orrery.perf.trace is private to perf",
            id="private-module-import",
        ),
        pytest.param(
            {**PRIVATE_PERF_MODULE, "lab/__init__.py": "from orrery.perf.trace import VALUE\n"},
            "orrery.perf.trace is private to perf",
            id="private-module-from-import",
        ),
        pytest.param(
            {**PRIVATE_PERF_MODULE, "lab/__init__.py": "from orrery.perf import trace\n"},
            "orrery.perf.trace is private to perf",
            id="private-module-as-name",
        ),
        pytest.param(
            {"common/__init__.py": "import torch\n"},
            "common may not import torch",
            id="torch-in-common",
        ),
        pytest.param(
            {"common/core.py": "from torch import nn\n"},
            "common may not import torch",
            id="torch-from-import-in-common",
        ),
        pytest.param(
            {"perf/__init__.py": "import orrery\n"},
            "perf may not import the top-level orrery",
            id="box-importing-top-level",
        ),
        pytest.param(
            {"perf/__init__.py": TYPE_CHECKING_IMPORT_OF_LAB},
            "perf may not import lab",
            id="under-type-checking",
        ),
        pytest.param(
            {"perf/__init__.py": "def f():\n    import orrery.lab\n"},
            "perf may not import lab",
            id="inside-a-function",
        ),
        pytest.param(
            {"interfaces/__init__.py": "from orrery import results, catalog\n"},
            "interfaces may not import catalog",
            id="second-name-of-from-import",
        ),
        pytest.param(
            {"interfaces/__init__.py": "import orrery.results, orrery.catalog\n"},
            "interfaces may not import catalog",
            id="second-name-of-import",
        ),
        pytest.param(
            {"perf/trace/impl.py": "", "lab/__init__.py": "from orrery.perf import trace\n"},
            "orrery.perf.trace is private to perf",
            id="private-namespace-package",
        ),
        pytest.param(
            {"__init__.py": "from orrery import results\n"},
            "the top-level orrery may not import orrery.results",
            id="top-level-importing-a-box",
        ),
        pytest.param(
            {"perf/x/y.py": "from .... import lab\n"},
            "relative import above the top-level orrery",
            id="relative-above-top-level",
        ),
        pytest.param(
            {"newbox/__init__.py": ""},
            "orrery.newbox is in no box of the box map",
            id="package-outside-the-map",
        ),
        pytest.param(
            {"util.py": ""},
            "orrery.util is in no box of the box map",
            id="module-outside-the-map",
        ),
    ],
)
def test_import_breaking_the_box_map_is_reported(
    tmp_path: Path, files: dict[str, str], expected: str
) -> None:
    violations = check_imports(_tree(tmp_path, files))

    assert len(violations) == 1, violations
    assert expected in violations[0]


def test_violation_names_the_file_and_line(tmp_path: Path) -> None:
    src = _tree(tmp_path, {"perf/__init__.py": "import json\nimport orrery.lab\n"})

    assert check_imports(src) == ["orrery/perf/__init__.py:2: perf may not import lab"]


@pytest.mark.parametrize(
    "files",
    [
        pytest.param({"lab/__init__.py": "import orrery.perf\n"}, id="allowed-box-root"),
        pytest.param(
            {"interfaces/__init__.py": "from orrery import lab, results\n"},
            id="allowed-roots-by-name",
        ),
        pytest.param(
            {"lab/__init__.py": "from orrery.perf import training_step\n"},
            id="name-from-allowed-root",
        ),
        pytest.param(
            {**PRIVATE_PERF_MODULE, "perf/__init__.py": "from .trace import VALUE\n"},
            id="own-private-module-relative",
        ),
        pytest.param(
            {**PRIVATE_PERF_MODULE, "perf/plan.py": "from orrery.perf.trace import VALUE\n"},
            id="own-private-module-absolute",
        ),
        pytest.param({"perf/__init__.py": "import torch\n"}, id="torch-outside-common"),
        pytest.param({"common/__init__.py": "import json\n"}, id="stdlib-in-common"),
        pytest.param({"__init__.py": "import importlib.metadata\n"}, id="stdlib-in-top-level"),
        pytest.param({"common/__init__.py": "\ufeffimport json\n"}, id="utf8-bom-source"),
    ],
)
def test_import_following_the_box_map_is_accepted(tmp_path: Path, files: dict[str, str]) -> None:
    assert check_imports(_tree(tmp_path, files)) == []
