"""Run mutmut on the functions a branch changed, and list the mutants that were not killed.

Usage, from the repository root (Linux or WSL)::

    uv run python scripts/mutmut_changed.py [--base origin/main] [--max-children N] [--retest]

The branch's changes are ``git diff --merge-base <base>`` under ``src/``: committed and
uncommitted changes to tracked files. Untracked files are not seen: ``git add`` them first.
Mutmut mutates only top-level functions and the methods of top-level classes, so a changed
line belongs to the one that holds it, and a changed nested function counts as a change to
its enclosing one. Changed code mutmut makes no mutants for (code outside any function,
decorated functions other than ``staticmethod`` and ``classmethod``, ``Protocol`` classes,
functions with nothing to mutate) is listed apart, to check by hand.

Mutants that already have a result in ``mutants/`` are not tested again. Mutmut drops a
result when the mutant's own function changes, or a test file that covers it. It does not see
other changes that could matter: to a function or constant the mutated function uses, to
``conftest.py`` or a test helper module, to a data file, or to a dependency. After one of
those, ``--retest`` tests every mutant of the changed functions again. Delete ``mutants/``
instead after deleting or renaming a test file, whose old copy there still runs, or when a
function that has tests is listed as "no tests".
"""

import argparse
import ast
import fnmatch
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

SOURCE_ROOT = "src/"
# Mutmut's separator between a class and its method in a mutant name.
CLASS_SEPARATOR = "\u01c1"
NOTHING_MATCHES = "Filtered for specific mutants, but nothing matches"
# Matches no mutant, so `mutmut run` with it updates the mutants, the test stats and the cached
# results, then stops (with NOTHING_MATCHES) before it tests anything.
NO_MUTANT = "no-such-mutant"
# Mutmut's warning that conftest.py or a file other than Python changed since mutants/ was made.
CHANGED_FILES = re.compile(r"^\s*(Warning: \d+ dependency file\(s\) changed .*)$", re.MULTILINE)
# The statuses that are not a result: mutmut has still to test these mutants.
UNDECIDED = frozenset({"not checked", "check was interrupted by user"})
# Seen after merging main into a branch: mutmut's cached stats no longer fit the tests.
BAD_TEST_RUN = "Failed to run pytest with args"
STALE_CACHE_HINT = (
    "If the tests pass on their own, mutmut's cache may be stale: delete mutants/ and re-run."
)

_FILE_HEADER = re.compile(r"^\+\+\+ (?:b/(?P<path>.+)|/dev/null)$")
_HUNK_HEADER = re.compile(r"^@@ -\d+(?:,(?P<old>\d+))? \+(?P<start>\d+)(?:,(?P<new>\d+))? @@")


def changed_lines(diff: str) -> dict[str, frozenset[int]]:
    """The new-side line numbers each Python file's hunks touch, from ``git diff -U0`` output.

    A hunk that only deletes lines marks the line before the deletion, so the function the
    deletion was in still counts as changed. A deleted file has no new side and is left out.
    """
    lines: dict[str, set[int]] = {}
    current: set[int] | None = None
    body = 0  # lines left in the current hunk, which are content, never headers
    for line in diff.split("\n"):  # not splitlines(): source may hold form feeds or U+2028
        if body:
            if not line.startswith("\\"):  # "\ No newline at end of file" is not counted
                body -= 1
            continue
        header = _FILE_HEADER.match(line)
        if header:
            path = header.group("path")
            current = lines.setdefault(path, set()) if path and path.endswith(".py") else None
            continue
        if line.startswith("+++ "):  # a header for a path this cannot read: drop its hunks
            current = None
            continue
        hunk = _HUNK_HEADER.match(line)
        if hunk:
            start = int(hunk.group("start"))
            new = int(hunk.group("new") or "1")
            body = int(hunk.group("old") or "1") + new
            if current is None:
                continue
            if new:
                current.update(range(start, start + new))
            elif start:
                current.add(start)
    return {path: frozenset(numbers) for path, numbers in lines.items() if numbers}


def module_name(path: str) -> str:
    """The module mutmut names a source file by: ``src/orrery/a/b.py`` is ``orrery.a.b``."""
    parts = list(PurePosixPath(path).relative_to(SOURCE_ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


@dataclass(frozen=True)
class Function:
    """A function or method mutmut can mutate, named as mutmut names it."""

    key: str  # orrery.a.b.x_function, or orrery.a.b.xǁClassǁmethod
    path: str
    line: int

    @property
    def pattern(self) -> str:
        """The glob for every mutant mutmut makes of this function."""
        return f"{self.key}__mutmut_*"


@dataclass(frozen=True)
class Outside:
    """Changed lines outside any function mutmut mutates."""

    path: str
    lines: tuple[int, ...]


@dataclass(frozen=True)
class Changes:
    functions: tuple[Function, ...]
    outside: tuple[Outside, ...]


def _span(node: ast.stmt) -> range:
    decorators: Sequence[ast.expr] = (
        node.decorator_list
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        else []
    )
    start = min([node.lineno, *(d.lineno for d in decorators)])
    end = node.end_lineno if node.end_lineno is not None else node.lineno
    return range(start, end + 1)


def _units(tree: ast.Module) -> Iterable[tuple[str, int, range]]:
    """Each top-level function and top-level class method: its mangled name, line and span."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            yield f"x_{node.name}", node.lineno, _span(node)
        elif isinstance(node, ast.ClassDef):
            for child in node.body:
                if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                    name = f"x{CLASS_SEPARATOR}{node.name}{CLASS_SEPARATOR}{child.name}"
                    yield name, child.lineno, _span(child)


def changed_code(path: str, source: str, lines: frozenset[int]) -> Changes:
    """The functions of one source file that hold a changed line, and the changed lines no
    function holds."""
    module = module_name(path)
    functions: list[Function] = []
    held: set[int] = set()
    for name, line, span in _units(ast.parse(source, filename=path)):
        touched = lines.intersection(span)
        if touched:
            key = f"{module}.{name}"
            # Overload stubs share their implementation's name, and so its mutants.
            if all(f.key != key for f in functions):
                functions.append(Function(key, path, line))
            held.update(touched)
    rest = tuple(sorted(lines - held))
    return Changes(tuple(functions), (Outside(path, rest),) if rest else ())


def parse_results(text: str) -> dict[str, str]:
    """Each mutant's status, from ``mutmut results --all true`` output."""
    statuses: dict[str, str] = {}
    for line in text.splitlines():
        key, sep, status = line.strip().rpartition(": ")
        if sep and "__mutmut_" in key:
            statuses[key] = status
    return statuses


def _mutants(function: Function, statuses: Mapping[str, str]) -> list[str]:
    return sorted(k for k in statuses if fnmatch.fnmatchcase(k, function.pattern))


@dataclass(frozen=True)
class Selection:
    """The mutants to test, as arguments for ``mutmut run``."""

    names: tuple[str, ...]
    testing: int
    reused: int  # mutants of the changed functions that keep the result they have


def select(changes: Changes, statuses: Mapping[str, str], *, retest: bool) -> Selection:
    """The changed functions' mutants that have no result yet, or all of them to ``retest``."""
    names: list[str] = []
    testing = reused = 0
    for function in changes.functions:
        mine = _mutants(function, statuses)
        todo = [k for k in mine if retest or statuses[k] in UNDECIDED]
        # One pattern for a whole function: mutmut matches every name against every mutant.
        names.extend([function.pattern] if todo and todo == mine else todo)
        testing += len(todo)
        reused += len(mine) - len(todo)
    return Selection(tuple(names), testing, reused)


@dataclass(frozen=True)
class Report:
    tested: int  # changed functions that have mutants
    not_killed: tuple[tuple[str, str], ...]  # (mutant, status)
    no_mutants: tuple[Function, ...]
    outside: tuple[Outside, ...]


def report(changes: Changes, statuses: Mapping[str, str]) -> Report:
    """The changed functions' mutants that were not killed, and the changed code that has
    no mutants."""
    not_killed: list[tuple[str, str]] = []
    no_mutants: list[Function] = []
    for function in changes.functions:
        mine = _mutants(function, statuses)
        if not mine:
            no_mutants.append(function)
        not_killed.extend((k, statuses[k]) for k in mine if statuses[k] != "killed")
    tested = len(changes.functions) - len(no_mutants)
    return Report(tested, tuple(not_killed), tuple(no_mutants), changes.outside)


def render(result: Report) -> str:
    out: list[str] = []
    if result.not_killed:
        out.append(f"Not killed in the changed functions ({len(result.not_killed)}):")
        out.extend(f"  {mutant}: {status}" for mutant, status in result.not_killed)
        out.append("Show one with: uv run mutmut show <mutant>")
    elif result.tested:
        out.append(f"Every mutant in the {_functions(result.tested)} was killed.")
    else:
        out.append("No changed function has mutants.")
    if result.no_mutants or result.outside:
        out.append("Changed, but mutmut made no mutants (check by hand):")
        out.extend(f"  {f.path}:{f.line} {f.key}" for f in result.no_mutants)
        out.extend(
            f"  {o.path}: line{'s' if len(o.lines) > 1 else ''} {_ranges(o.lines)}"
            for o in result.outside
        )
    return "\n".join(out)


def _functions(count: int) -> str:
    return f"{count} changed function{'' if count == 1 else 's'}"


def _ranges(lines: Sequence[int]) -> str:
    parts: list[str] = []
    start = prev = lines[0]
    for n in [*lines[1:], None]:
        if n is not None and n == prev + 1:
            prev = n
            continue
        parts.append(str(start) if start == prev else f"{start}-{prev}")
        if n is not None:
            start = prev = n
    return ", ".join(parts)


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-c", "core.quotePath=false", *args],
        check=True,
        capture_output=True,
        encoding="utf-8",
    ).stdout


def _mutmut(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "mutmut", *args], capture_output=True, text=True, check=False
    )


class MutmutFailed(Exception):
    def __init__(self, process: subprocess.CompletedProcess[str]) -> None:
        self.output = process.stdout + process.stderr
        self.returncode = process.returncode
        super().__init__(self.output)


def _run_mutants(names: Sequence[str], max_children: int | None) -> str:
    """Run ``mutmut run`` on the named mutants, and return its output."""
    options = ["--max-children", str(max_children)] if max_children is not None else []
    run = _mutmut("run", *options, *names)
    output = run.stdout + run.stderr
    if run.returncode != 0 and NOTHING_MATCHES not in output:
        raise MutmutFailed(run)
    return output


def _statuses() -> dict[str, str]:
    results = _mutmut("results", "--all", "true")
    if results.returncode != 0:
        raise MutmutFailed(results)
    return parse_results(results.stdout)


def _test(changes: Changes, *, max_children: int | None, retest: bool) -> dict[str, str]:
    """Test the changed functions' mutants that need it, and return every mutant's status."""
    print("Updating the mutants and the test stats...", flush=True)
    warning = CHANGED_FILES.search(_run_mutants([NO_MUTANT], max_children))
    if warning:
        print(warning.group(1))
    statuses = _statuses()
    selection = select(changes, statuses, retest=retest)
    kept = (
        f" ({selection.reused} keep an earlier result; --retest tests them again)"
        if selection.reused
        else ""
    )
    print(
        f"Testing {selection.testing} mutants in {_functions(len(changes.functions))}{kept}...",
        flush=True,
    )
    if not selection.names:
        return statuses
    _run_mutants(selection.names, max_children)
    return _statuses()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--base", default="origin/main", help="what the branch is compared to")
    parser.add_argument("--max-children", type=int, help="mutmut's worker count")
    parser.add_argument(
        "--retest", action="store_true", help="test mutants that already have a result again"
    )
    args = parser.parse_args(argv)
    base: str = args.base
    max_children: int | None = args.max_children
    retest: bool = args.retest

    try:
        # The prefixes override diff.noprefix and diff.mnemonicPrefix, which changed_lines
        # could not read.
        diff = _git(
            "diff", "-U0", "--no-color", "--no-ext-diff", "--src-prefix=a/", "--dst-prefix=b/",
            "--merge-base", base, "--", "src/",
        )  # fmt: skip
    except subprocess.CalledProcessError as error:
        print(error.stderr, file=sys.stderr, end="")
        return error.returncode
    functions: list[Function] = []
    outside: list[Outside] = []
    for path, lines in sorted(changed_lines(diff).items()):
        found = changed_code(path, Path(path).read_text(encoding="utf-8"), lines)
        functions.extend(found.functions)
        outside.extend(found.outside)
    changes = Changes(tuple(functions), tuple(outside))
    if not changes.functions:
        print(render(report(changes, {})))
        return 0

    try:
        statuses = _test(changes, max_children=max_children, retest=retest)
    except MutmutFailed as error:
        print(error.output, file=sys.stderr)
        if BAD_TEST_RUN in error.output:
            print(STALE_CACHE_HINT, file=sys.stderr)
        return error.returncode
    print(render(report(changes, statuses)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
