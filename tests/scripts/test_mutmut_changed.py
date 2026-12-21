"""The helper that runs mutmut on the functions a branch changed (``scripts/mutmut_changed.py``)."""

import subprocess
from pathlib import Path

import mutmut_changed as mc
import pytest

PATH = "src/orrery/box/mod.py"
SOURCE = '''\
"""A module."""

LIMIT = 3


def top(x: int) -> int:
    def inner(y: int) -> int:
        return y + 1

    return inner(x) * LIMIT


@staticmethod
def decorated() -> int:
    return 1


class Thing:
    size = 2

    def method(self) -> int:
        return self.size + 1

    @classmethod
    def build(cls) -> "Thing":
        return cls()

    class Inner:
        def deep(self) -> int:
            return 0


async def later() -> int:
    return 2
'''


def test_changed_lines_reads_added_and_modified_hunks() -> None:
    diff = (
        "diff --git a/src/a.py b/src/a.py\n"
        "--- a/src/a.py\n"
        "+++ b/src/a.py\n"
        "@@ -3,2 +3,3 @@ def f():\n"
        "-old\n-old\n+new\n+new\n+new\n"
        "@@ -10 +11 @@ def g():\n"
        "-old\n+new\n"
    )
    assert mc.changed_lines(diff) == {"src/a.py": frozenset({3, 4, 5, 11})}


def test_changed_lines_marks_the_line_before_a_pure_deletion() -> None:
    diff = "+++ b/src/a.py\n@@ -7,2 +6,0 @@\n-gone\n-gone\n"
    assert mc.changed_lines(diff) == {"src/a.py": frozenset({6})}


def test_changed_lines_ignores_a_deletion_at_the_top_of_a_file() -> None:
    assert mc.changed_lines("+++ b/src/a.py\n@@ -1,2 +0,0 @@\n-x\n-y\n") == {}


def test_changed_lines_skips_deleted_and_non_python_files() -> None:
    diff = (
        "--- a/src/gone.py\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-x\n-y\n"
        "--- a/src/data.yaml\n+++ b/src/data.yaml\n@@ -1 +1 @@\n-a: 1\n+a: 2\n"
        "--- a/src/kept.py\n+++ b/src/kept.py\n@@ -2 +2 @@\n-x = 1\n+x = 2\n"
    )
    assert mc.changed_lines(diff) == {"src/kept.py": frozenset({2})}


def test_changed_lines_never_reads_hunk_content_as_headers() -> None:
    # The first hunk adds a line whose text is "++ b/src/other.py"; the second hunk is still a.py's.
    diff = "+++ b/src/a.py\n@@ -1 +1,2 @@\n-x\n+++ b/src/other.py\n+y\n@@ -9 +10 @@\n-p\n+q\n"
    assert mc.changed_lines(diff) == {"src/a.py": frozenset({1, 2, 10})}


def test_changed_lines_skips_no_newline_markers() -> None:
    # The marker is not one of the hunk's lines, so "+++ b/src/b.py" after it is still content.
    diff = (
        "+++ b/src/a.py\n"
        "@@ -1 +1 @@\n-x\n\\ No newline at end of file\n+++ b/src/b.py\n"
        "@@ -4 +4 @@\n-p\n+q\n"
    )
    assert mc.changed_lines(diff) == {"src/a.py": frozenset({1, 4})}


def test_changed_lines_from_a_real_git_diff(tmp_path: Path) -> None:
    _init(tmp_path)
    module = tmp_path / "src" / "m.py"
    module.parent.mkdir()
    module.write_text("a = 1\nb = 2\nc = 3\nd = 4\n", encoding="utf-8")
    _commit(tmp_path)
    module.write_text("a = 1\nB = 2\nc = 3\nd = 4\ne = 5\n", encoding="utf-8")
    diff = subprocess.run(
        ["git", "-C", str(tmp_path), "diff", "-U0", "--no-color"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert mc.changed_lines(diff) == {"src/m.py": frozenset({2, 5})}


def test_module_name_follows_mutmut() -> None:
    assert mc.module_name("src/orrery/a/b.py") == "orrery.a.b"
    assert mc.module_name("src/orrery/a/__init__.py") == "orrery.a"


def _keys(lines: set[int], path: str = PATH) -> list[str]:
    return [f.key for f in mc.changed_code(path, SOURCE, frozenset(lines)).functions]


def test_a_change_in_a_function_names_that_function() -> None:
    assert _keys({10}) == ["orrery.box.mod.x_top"]


def test_a_change_in_a_nested_function_names_the_enclosing_one() -> None:
    assert _keys({8}) == ["orrery.box.mod.x_top"]


def test_a_change_in_a_method_names_it_with_its_class() -> None:
    sep = mc.CLASS_SEPARATOR
    assert _keys({22}) == [f"orrery.box.mod.x{sep}Thing{sep}method"]


def test_a_change_to_a_decorator_counts_as_a_change_to_its_function() -> None:
    sep = mc.CLASS_SEPARATOR
    assert _keys({13, 24}) == [
        "orrery.box.mod.x_decorated",
        f"orrery.box.mod.x{sep}Thing{sep}build",
    ]


def test_async_functions_count() -> None:
    assert _keys({34}) == ["orrery.box.mod.x_later"]


def test_a_package_init_drops_init_from_the_name() -> None:
    assert _keys({10}, "src/orrery/box/__init__.py") == ["orrery.box.x_top"]


def test_changes_outside_functions_are_listed_apart() -> None:
    changes = mc.changed_code(PATH, SOURCE, frozenset({3, 10, 19, 28, 29}))
    assert [f.key for f in changes.functions] == ["orrery.box.mod.x_top"]
    # Module and class-body lines, and a nested class's methods, which mutmut does not mutate.
    assert changes.outside == (mc.Outside(PATH, (3, 19, 28, 29)),)


def test_a_function_records_its_def_line() -> None:
    (function,) = mc.changed_code(PATH, SOURCE, frozenset({15})).functions
    assert (function.path, function.line) == (PATH, 14)


def test_parse_results_reads_each_mutant_status() -> None:
    sep = mc.CLASS_SEPARATOR
    text = (
        "    orrery.a.x_f__mutmut_1: killed\n"
        f"    orrery.a.x{sep}C{sep}m__mutmut_2: survived\n"
        "    orrery.a.x_f__mutmut_3: no tests\n"
        "some other line: here\n"
    )
    assert mc.parse_results(text) == {
        "orrery.a.x_f__mutmut_1": "killed",
        f"orrery.a.x{sep}C{sep}m__mutmut_2": "survived",
        "orrery.a.x_f__mutmut_3": "no tests",
    }


def test_report_keeps_only_the_changed_functions_mutants_not_killed() -> None:
    f = mc.Function("orrery.a.x_f", "src/orrery/a.py", 1)
    statuses = {
        "orrery.a.x_f__mutmut_1": "killed",
        "orrery.a.x_f__mutmut_2": "survived",
        "orrery.a.x_f__mutmut_10": "timeout",
        "orrery.a.x_fg__mutmut_1": "survived",  # another function sharing the prefix
        "orrery.a.x_g__mutmut_1": "survived",
    }
    result = mc.report(mc.Changes((f,), ()), statuses)
    assert result.tested == 1
    assert result.not_killed == (
        ("orrery.a.x_f__mutmut_10", "timeout"),
        ("orrery.a.x_f__mutmut_2", "survived"),
    )
    assert result.no_mutants == ()


def test_report_lists_changed_functions_mutmut_made_no_mutants_for() -> None:
    f = mc.Function("orrery.a.x_f", "src/orrery/a.py", 1)
    g = mc.Function("orrery.a.x_g", "src/orrery/a.py", 5)
    outside = (mc.Outside("src/orrery/a.py", (9,)),)
    result = mc.report(mc.Changes((f, g), outside), {"orrery.a.x_g__mutmut_1": "killed"})
    assert result.tested == 1
    assert result.not_killed == ()
    assert result.no_mutants == (f,)
    assert result.outside == outside


def test_render_lists_survivors_and_what_to_check_by_hand() -> None:
    result = mc.Report(
        tested=2,
        not_killed=(("orrery.a.x_f__mutmut_2", "survived"),),
        no_mutants=(mc.Function("orrery.a.x_g", "src/orrery/a.py", 5),),
        outside=(mc.Outside("src/orrery/a.py", (1, 2, 3, 7, 9, 10)),),
    )
    assert mc.render(result) == (
        "Not killed in the changed functions (1):\n"
        "  orrery.a.x_f__mutmut_2: survived\n"
        "Show one with: uv run mutmut show <mutant>\n"
        "Changed, but mutmut made no mutants (check by hand):\n"
        "  src/orrery/a.py:5 orrery.a.x_g\n"
        "  src/orrery/a.py: lines 1-3, 7, 9-10"
    )


def test_render_says_when_everything_was_killed() -> None:
    result = mc.Report(3, (), (), ())
    assert mc.render(result) == "Every mutant in the 3 changed functions was killed."


def test_render_counts_one_function_in_the_singular() -> None:
    result = mc.Report(1, (), (), ())
    assert mc.render(result) == "Every mutant in the 1 changed function was killed."


def test_render_says_when_no_changed_function_has_mutants() -> None:
    result = mc.Report(0, (), (), (mc.Outside("src/a.py", (4,)),))
    assert mc.render(result) == (
        "No changed function has mutants.\n"
        "Changed, but mutmut made no mutants (check by hand):\n"
        "  src/a.py: line 4"
    )


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _init(repo: Path) -> None:
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "core.autocrlf", "false")


def _commit(repo: Path) -> None:
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "base")


def test_main_without_changed_functions_does_not_run_mutmut(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _init(tmp_path)
    module = tmp_path / "src" / "orrery" / "mod.py"
    module.parent.mkdir(parents=True)
    module.write_text("LIMIT = 1\n\n\ndef f() -> int:\n    return LIMIT\n", encoding="utf-8")
    _commit(tmp_path)
    # Changed after the base: a module-level line, uncommitted.
    module.write_text("LIMIT = 2\n\n\ndef f() -> int:\n    return LIMIT\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def no_mutmut(*args: str) -> subprocess.CompletedProcess[str]:
        raise AssertionError(f"mutmut ran: {args}")

    monkeypatch.setattr(mc, "_mutmut", no_mutmut)
    assert mc.main(["--base", "main"]) == 0
    assert capsys.readouterr().out == (
        "No changed function has mutants.\n"
        "Changed, but mutmut made no mutants (check by hand):\n"
        "  src/orrery/mod.py: line 1\n"
    )


def test_changed_lines_drops_hunks_under_a_header_it_cannot_read() -> None:
    # git quotes a non-ASCII path unless core.quotePath is off; its hunks are not m.py's.
    diff = (
        '+++ b/src/m.py\n@@ -2 +2 @@\n-x\n+y\n+++ "b/src/\\303\\251.py"\n@@ -0,0 +1,2 @@\n+a\n+b\n'
    )
    assert mc.changed_lines(diff) == {"src/m.py": frozenset({2})}


def test_changed_lines_splits_only_on_newlines() -> None:
    # A line holding U+2028 is one diff line; splitting on it would throw the hunk count off.
    diff = (
        "+++ b/src/a.py\n@@ -1 +1 @@\n-x\n+s = 'a\u2028+++ b/src/other.py'\n@@ -5 +5 @@\n-p\n+q\n"
    )
    assert mc.changed_lines(diff) == {"src/a.py": frozenset({1, 5})}


OVERLOADED = """\
from typing import overload


class C:
    @overload
    def m(self, x: int) -> int: ...
    @overload
    def m(self, x: str) -> str: ...
    def m(self, x: int | str) -> int | str:
        return x
"""


def test_overloads_of_a_method_count_once() -> None:
    changes = mc.changed_code(PATH, OVERLOADED, frozenset({6, 10}))
    sep = mc.CLASS_SEPARATOR
    assert [f.key for f in changes.functions] == [f"orrery.box.mod.x{sep}C{sep}m"]


FUNCTION_V1 = "def f(x: int) -> int:\n    return x + 1\n"
FUNCTION_V2 = "def f(x: int) -> int:\n    return x + 2\n"


@pytest.fixture
def changed_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repository whose ``f`` in ``src/orrery/mod.py`` changed after ``main``."""
    _init(tmp_path)
    module = tmp_path / "src" / "orrery" / "mod.py"
    module.parent.mkdir(parents=True)
    module.write_text(FUNCTION_V1, encoding="utf-8")
    _commit(tmp_path)
    module.write_text(FUNCTION_V2, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _completed(code: int, out: str = "", err: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, out, err)


class FakeMutmut:
    """Stands in for mutmut: records each call and answers from a script of results."""

    def __init__(self, run: subprocess.CompletedProcess[str], results: str = "") -> None:
        self.calls: list[tuple[str, ...]] = []
        self.answers = {"run": run, "results": _completed(0, results)}

    def __call__(self, *args: str) -> subprocess.CompletedProcess[str]:
        self.calls.append(args)
        return self.answers[args[0]]


def test_main_runs_only_the_changed_functions_and_reports_survivors(
    changed_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    results = (
        "    orrery.mod.x_f__mutmut_1: killed\n"
        "    orrery.mod.x_f__mutmut_2: survived\n"
        "    orrery.other.x_g__mutmut_1: survived\n"
    )
    fake = FakeMutmut(_completed(0), results)
    monkeypatch.setattr(mc, "_mutmut", fake)
    assert mc.main(["--base", "main", "--max-children", "3"]) == 0
    assert fake.calls == [
        ("run", "--max-children", "3", "orrery.mod.x_f__mutmut_*"),
        ("results", "--all", "true"),
    ]
    assert capsys.readouterr().out == (
        "Running mutmut on 1 changed function...\n"
        "Not killed in the changed functions (1):\n"
        "  orrery.mod.x_f__mutmut_2: survived\n"
        "Show one with: uv run mutmut show <mutant>\n"
    )


def test_main_reads_the_diff_whatever_the_git_prefix_settings(
    changed_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _git(changed_repo, "config", "diff.noprefix", "true")
    _git(changed_repo, "config", "diff.mnemonicPrefix", "true")
    fake = FakeMutmut(_completed(0))
    monkeypatch.setattr(mc, "_mutmut", fake)
    assert mc.main(["--base", "main"]) == 0
    assert fake.calls[0] == ("run", "orrery.mod.x_f__mutmut_*")


def test_main_reports_a_mutmut_failure_with_its_output(
    changed_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeMutmut(_completed(2, "collecting\n", "failed to collect stats"))
    monkeypatch.setattr(mc, "_mutmut", fake)
    assert mc.main(["--base", "main"]) == 2
    assert [c[0] for c in fake.calls] == ["run"]
    assert "failed to collect stats" in capsys.readouterr().err


def test_main_goes_on_when_no_changed_function_has_mutants(
    changed_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeMutmut(
        _completed(
            1,
            "",
            (
                "AssertionError: Filtered for specific mutants, but nothing matches\n\n"
                "Filter: ('orrery.mod.x_f__mutmut_*',)"
            ),
        )
    )
    monkeypatch.setattr(mc, "_mutmut", fake)
    assert mc.main(["--base", "main"]) == 0
    assert capsys.readouterr().out == (
        "Running mutmut on 1 changed function...\n"
        "No changed function has mutants.\n"
        "Changed, but mutmut made no mutants (check by hand):\n"
        "  src/orrery/mod.py:1 orrery.mod.x_f\n"
    )


def test_main_reports_a_results_failure(
    changed_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeMutmut(_completed(0))
    fake.answers["results"] = _completed(3, "", "no mutants directory")
    monkeypatch.setattr(mc, "_mutmut", fake)
    assert mc.main(["--base", "main"]) == 3
    assert "no mutants directory" in capsys.readouterr().err


def test_main_shows_gits_error_for_a_bad_base(
    changed_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(mc, "_mutmut", FakeMutmut(_completed(0)))
    assert mc.main(["--base", "no-such-branch"]) != 0
    assert "no-such-branch" in capsys.readouterr().err


def test_main_reads_a_non_ascii_path(changed_repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    other = changed_repo / "src" / "orrery" / "caf\u00e9.py"
    other.write_text(FUNCTION_V1, encoding="utf-8")
    _commit(changed_repo)  # main now holds both modules, at v2 and v1
    _git(changed_repo, "tag", "base", "HEAD")
    (changed_repo / "src" / "orrery" / "mod.py").write_text(FUNCTION_V1, encoding="utf-8")
    other.write_text(FUNCTION_V2, encoding="utf-8")
    fake = FakeMutmut(_completed(0))
    monkeypatch.setattr(mc, "_mutmut", fake)
    assert mc.main(["--base", "base"]) == 0
    assert fake.calls[0] == ("run", "orrery.caf\u00e9.x_f__mutmut_*", "orrery.mod.x_f__mutmut_*")


def test_main_suggests_clearing_the_cache_when_mutmut_cannot_run_the_tests(
    changed_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = FakeMutmut(
        _completed(
            1,
            "",
            (
                "mutmut.runners.harness.BadTestExecutionCommandsException: "
                "Failed to run pytest with args: ['--rootdir=.', '-x']"
            ),
        )
    )
    monkeypatch.setattr(mc, "_mutmut", fake)
    assert mc.main(["--base", "main"]) == 1
    assert mc.STALE_CACHE_HINT in capsys.readouterr().err


def test_main_gives_no_cache_hint_for_other_failures(
    changed_repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(mc, "_mutmut", FakeMutmut(_completed(2, "", "failed to collect stats")))
    assert mc.main(["--base", "main"]) == 2
    assert mc.STALE_CACHE_HINT not in capsys.readouterr().err
