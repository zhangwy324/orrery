import io
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from orrery.common import (
    ResolvedTrainingJob,
    RunId,
    fixtures,
)
from orrery.interfaces import main
from orrery.interfaces.plan_text import plan_text
from orrery.lab import PresetResolver

PRESET = "target:\n  preset: large-dense-multi-rack\n"


@pytest.fixture(autouse=True)
def in_a_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


def _file(text: str, name: str = "request.yaml") -> str:
    Path(name).write_text(text, encoding="utf-8")
    return name


def _plan_of_the_preset() -> str:
    job = PresetResolver().resolve(fixtures.preset_training_request(), RunId("run-1"))
    assert isinstance(job, ResolvedTrainingJob)
    return plan_text(job)


def test_plan_prints_the_resolved_request(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", _file(PRESET)]) == 0
    out, err = capsys.readouterr()
    assert out == _plan_of_the_preset() + "\n"
    assert err == ""


def test_plan_of_an_infeasible_request_prints_why_and_exits_1(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["plan", _file(PRESET + "  nodes: 20\n")]) == 1
    out, err = capsys.readouterr()
    assert out.startswith("This request cannot be met: the request asks for 20 nodes, ")
    assert err == ""
    assert main(["plan", _file(out.split("as a request file:\n\n")[1])]) == 0


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        (None, "cannot read: "),
        ("target: [", "invalid YAML: "),
        ("targt: {}\n", "targt: Extra inputs are not permitted"),
        ("target:\n  preset: nope\n", "the catalogue has no preset 'nope'"),
        (PRESET + "seed: 3\n", "Orrery cannot change seed of a preset yet"),
        ("fidelity: modeled\n", "Orrery cannot complete this request yet"),
    ],
)
def test_plan_reports_a_request_it_cannot_use_on_stderr_and_exits_2(
    text: str | None, problem: str, capsys: pytest.CaptureFixture[str]
) -> None:
    path = "missing.yaml" if text is None else _file(text)
    assert main(["plan", path]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith(f"orrery plan: error: {path}: {problem}")
    assert err.count(path) == 1


@pytest.mark.parametrize("argv", [[], ["plan"], ["plan", "a", "b"], ["submit"], ["plan", "--x"]])
def test_wrong_usage_is_reported_on_stderr_and_exits_2(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as caught:
        main(argv)
    assert caught.value.code == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("usage: orrery")


@pytest.mark.parametrize(
    ("argv", "shown"),
    [
        (
            ["--help"],
            [
                "usage: orrery [-h] <command> ...",
                "Simulate a frontier AI lab on one machine.",
                "commands: <command> plan show how a training request would be completed",
            ],
        ),
        (
            ["plan", "--help"],
            [
                "usage: orrery plan [-h] request.yaml",
                "Runs nothing.",
                "request.yaml the request file",
                "Exit status: 0 if the request can be met, 1 if it cannot",
            ],
        ),
    ],
)
def test_help_shows_the_usage_and_what_each_part_is(
    argv: list[str], shown: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as caught:
        main(argv)
    assert caught.value.code == 0
    out = " ".join(capsys.readouterr().out.split())
    for text in shown:
        assert text in out


def test_output_escapes_what_its_encoding_lacks(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252", newline="\n"))
    main(["plan", _file(PRESET)])
    print("\u6a21")
    sys.stdout.flush()
    assert raw.getvalue().endswith(b"\n\\u6a21\n")


def test_command_can_print_to_a_stream_without_an_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    assert main(["plan", _file(PRESET)]) == 0
    assert out.getvalue() == _plan_of_the_preset() + "\n"


def _command() -> str:
    command = shutil.which("orrery", path=str(Path(sys.executable).parent))
    assert command is not None, "the orrery command is not installed: run `uv sync`"
    return command


def _orrery(*args: str) -> subprocess.CompletedProcess[bytes]:
    """Run the installed command, as a shell would find it, with its output piped."""
    env = {name: v for name, v in os.environ.items() if not name.startswith("PYTHON")}
    return subprocess.run(
        [_command(), *args], capture_output=True, env=env, timeout=60, check=False
    )


def test_installed_command_plans_the_preset() -> None:
    done = _orrery("plan", _file(PRESET))
    assert done.stderr == b""
    assert done.stdout.decode("ascii").splitlines() == _plan_of_the_preset().splitlines()
    assert done.returncode == 0


def test_installed_command_exits_with_the_code_of_each_outcome() -> None:
    infeasible = _orrery("plan", _file(PRESET + "  nodes: 20\n"))
    assert (infeasible.returncode, infeasible.stderr) == (1, b"")
    missing = _orrery("plan", "\u6a21.yaml")
    assert (missing.returncode, missing.stdout) == (2, b"")
    assert missing.stderr.startswith(b"orrery plan: error: ")
    assert b"Traceback" not in missing.stderr
    assert _orrery().returncode == 2


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full")
def test_output_that_cannot_be_written_is_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _file(PRESET)
    problem = "orrery plan: error: [Errno 28] No space left on device"
    with open("/dev/full", "w") as full:
        done = subprocess.run(
            [_command(), "plan", path], stdout=full, stderr=subprocess.PIPE, check=False
        )
        assert (done.returncode, done.stderr.decode().splitlines()) == (2, [problem])
        monkeypatch.setattr(sys, "stdout", full)
        assert main(["plan", path]) == 2
        assert capsys.readouterr().err.splitlines() == [problem]
