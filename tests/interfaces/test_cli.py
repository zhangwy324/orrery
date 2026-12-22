"""The ``orrery`` command: in this process, as a process of its own, and at a terminal."""

import io
import os
import select
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from orrery.common import (
    ConfirmedJob,
    JobAccounting,
    ResolvedTrainingJob,
    ResultDir,
    RunId,
    VirtualTime,
    fixtures,
)
from orrery.interfaces import main
from orrery.interfaces.plan_text import plan_text
from orrery.lab import PresetResolver
from orrery.results import read_tracked_runs

PRESET = "target:\n  preset: large-dense-multi-rack\n"
ACCEPT = ["--accept-defaults", "--accept-conflicts"]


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


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["plan"],
        ["plan", "a", "b"],
        ["submit"],
        ["plan", "--x"],
        ["sbatch", "--wait"],
        ["sbatch", "--wait", "job.sh", "--lab-dir"],
        ["sbatch", "--wait", "--nodes=4", "job.sh"],
        ["report"],
    ],
)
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
                "sbatch run a batch script's job in a simulated lab",
                "report summarize what happened in a finished lab",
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
        (
            ["sbatch", "--help"],
            [
                "[-W] [--lab-dir DIR] [--accept-defaults] [--accept-conflicts] job.sh",
                "Run a batch script's training job in a new simulated lab",
                "job.sh the batch script",
                "-W, --wait wait for the job to end",
                "--lab-dir DIR the folder for the lab's files",
                "--accept-defaults accept the defaults the job uses, without being asked",
                "--accept-conflicts accept the rules that had to give way, without being asked",
                "Exit status: 0 if the job completed, 1 if it ended any other way or the request "
                "cannot be met, 2 for an error, 3 if you did not accept the job, 130 if "
                "interrupted.",
            ],
        ),
        (
            ["report", "--help"],
            [
                "usage: orrery report [-h] DIR",
                "Summarize what happened in a finished lab",
                "DIR the lab's folder",
                "Exit status: 0 if the report was made, however the jobs ended, 2 for an error.",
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
        [_command(), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        env=env,
        timeout=60,
        check=False,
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
    # Short enough to be still buffered when the command ends, and Python tries it once more.
    with open("/dev/full", "w") as full:
        done = subprocess.run(
            [_command(), "plan", _file(PRESET + "  nodes: 20\n")],
            stdout=full,
            stderr=subprocess.PIPE,
            check=False,
        )
    assert (done.returncode, done.stderr.decode().splitlines()) == (2, [problem])


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full")
def test_a_job_whose_preview_cannot_be_written_is_not_run() -> None:
    script = _script()
    with open("/dev/full", "w") as full:
        done = subprocess.run(
            [_command(), "sbatch", "--wait", *ACCEPT, script],
            stdout=full,
            stderr=subprocess.PIPE,
            check=False,
        )
    assert done.returncode == 2
    assert _folders() == []


@pytest.mark.parametrize(
    "argv", [["plan", "request.yaml"], ["sbatch", "--wait", *ACCEPT, "job.sh"]]
)
def test_closed_standard_output_is_an_error_and_nothing_is_run(
    argv: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _script()
    monkeypatch.setattr(sys, "stdout", None)
    assert main(argv) == 2
    assert capsys.readouterr().err == f"orrery {argv[0]}: error: standard output is closed\n"
    assert _folders() == []


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX shell")
def test_installed_command_reports_a_closed_standard_output() -> None:
    done = subprocess.run(
        ["sh", "-c", '"$0" plan "$1" >&-', _command(), _file(PRESET)],
        stderr=subprocess.PIPE,
        check=False,
    )
    assert done.returncode == 2
    assert done.stderr == b"orrery plan: error: standard output is closed\n"


# orrery sbatch


def _script(directives: str = "", request: str = PRESET) -> str:
    _file(request)
    return _file(f"#!/bin/bash\n{directives}orrery job request.yaml\n", "job.sh")


def _folders() -> list[str]:
    return sorted(path.name for path in Path().iterdir() if path.is_dir())


class _Terminal(io.StringIO):
    """A terminal someone types ``answers`` at, or presses Ctrl-C, if they are None."""

    def __init__(self, answers: str | None = "") -> None:
        super().__init__(answers)
        self._interrupted = answers is None

    def isatty(self) -> bool:
        return True

    def readline(self, size: int | None = -1, /) -> str:
        if self._interrupted:
            raise KeyboardInterrupt
        return super().readline(-1 if size is None else size)


def _answering(monkeypatch: pytest.MonkeyPatch, answers: str | None) -> io.StringIO:
    """Put a terminal in place of the standard streams; what the command prints on it."""
    shown = _Terminal()
    monkeypatch.setattr(sys, "stdin", _Terminal(answers))
    monkeypatch.setattr(sys, "stdout", shown)
    return shown


DEFAULTS_QUESTION = """
This job uses defaults for fidelity, proxy.dataset, proxy.hyperparameters, proxy.seed,
proxy.tokenizer, target.time_limit, time_budget. Accept? [y/N] """
CONFLICTS_QUESTION = """
This job has conflicts, relaxing tokens_per_parameter. Accept? [y/N] """
RAN = "\nLab folder: lab-1\nSubmitted batch job 1\nJob 1 ended: COMPLETED\n"


def test_sbatch_previews_and_runs_an_accepted_job(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["sbatch", "--wait", *ACCEPT, _script()]) == 0
    out, err = capsys.readouterr()
    assert out == _plan_of_the_preset() + "\n" + RAN
    assert err == ""
    (accounting,) = ResultDir(Path("lab-1")).read_accounting()
    assert accounting.state == "COMPLETED"


def test_sbatch_exits_1_if_the_job_does_not_complete(capsys: pytest.CaptureFixture[str]) -> None:
    script = _script("#SBATCH --nodes=16\n#SBATCH --time=24:00:00\n")
    assert main(["sbatch", "-W", *ACCEPT, script]) == 1
    out, err = capsys.readouterr()
    assert out.endswith("Submitted batch job 1\nJob 1 ended: TIMEOUT\n")
    assert err == ""
    assert main(["report", "lab-1"]) == 0


def test_sbatch_without_wait_is_refused_saying_what_to_add(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["sbatch", *ACCEPT, _script()]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith(
        "orrery sbatch: error: a job cannot run in the background yet: add --wait"
    )
    assert _folders() == []


def test_sbatch_of_an_infeasible_request_prints_why_and_exits_1(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["sbatch", "--wait", *ACCEPT, _script("#SBATCH --nodes=20\n")]) == 1
    out, err = capsys.readouterr()
    assert out.startswith("This request cannot be met: the request asks for 20 nodes, ")
    assert err == ""
    assert _folders() == []


@pytest.mark.parametrize(
    ("directives", "request_", "problem"),
    [
        ("#SBATCH --mem=4G\n", PRESET, "job.sh: line 2: '--mem=4G' is not supported"),
        ("", "target:\n  preset: nope\n", "job.sh: the catalogue has no preset 'nope'"),
    ],
)
def test_sbatch_reports_a_script_it_cannot_use(
    directives: str, request_: str, problem: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["sbatch", "--wait", *ACCEPT, _script(directives, request_)]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith(f"orrery sbatch: error: {problem}")
    assert _folders() == []


# orrery sbatch: accepting the job


@pytest.mark.parametrize(
    ("flags", "answers", "asked"),
    [
        ([], "y\nyes\n", [DEFAULTS_QUESTION, CONFLICTS_QUESTION]),
        ([], " Y \nYES\n", [DEFAULTS_QUESTION, CONFLICTS_QUESTION]),
        (["--accept-defaults"], "y\n", [CONFLICTS_QUESTION]),
        (["--accept-conflicts"], "y\n", [DEFAULTS_QUESTION]),
        (ACCEPT, "", []),
    ],
)
def test_sbatch_asks_only_for_what_no_flag_accepts(
    flags: list[str], answers: str, asked: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script()
    shown = _answering(monkeypatch, answers)
    assert main(["sbatch", "--wait", *flags, script]) == 0
    assert shown.getvalue() == _plan_of_the_preset() + "\n" + "".join(asked) + RAN


@pytest.mark.parametrize(
    ("answers", "asked"),
    [
        ("n\n", 1),
        ("\n", 1),
        ("yep\n", 1),
        ("", 1),  # the end of the input
        (None, 1),  # Ctrl-C
        ("y\nn\n", 2),
        ("y\n", 2),
    ],
)
def test_a_job_that_is_not_accepted_is_not_run_and_leaves_no_folder(
    answers: str | None, asked: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = _script()
    shown = _answering(monkeypatch, answers)
    assert main(["sbatch", "--wait", script]) == 3
    assert shown.getvalue().endswith("Not accepted: nothing was run.\n")
    assert shown.getvalue().count("Accept? [y/N] ") == asked
    assert _folders() == []


def test_an_answer_that_is_not_text_is_not_a_yes(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script()
    _answering(monkeypatch, "")
    typed = io.TextIOWrapper(io.BytesIO(b"y\xff\n"), encoding="utf-8")
    monkeypatch.setattr(typed, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(sys, "stdin", typed)
    assert main(["sbatch", "--wait", script]) == 3


@pytest.mark.parametrize(
    ("flags", "problem"),
    [
        (
            [],
            "this job uses defaults for fidelity, proxy.dataset, proxy.hyperparameters, "
            "proxy.seed, proxy.tokenizer, target.time_limit, time_budget and has conflicts, "
            "relaxing tokens_per_parameter. There is no terminal to ask at: to accept that, add "
            "--accept-defaults --accept-conflicts",
        ),
        (
            ["--accept-defaults"],
            "this job has conflicts, relaxing tokens_per_parameter. There is no terminal to ask "
            "at: to accept that, add --accept-conflicts",
        ),
        (
            ["--accept-conflicts"],
            "this job uses defaults for fidelity, proxy.dataset, proxy.hyperparameters, "
            "proxy.seed, proxy.tokenizer, target.time_limit, time_budget. There is no terminal "
            "to ask at: to accept that, add --accept-defaults",
        ),
    ],
)
@pytest.mark.parametrize("piped", ["stdin", "stdout", "no stdin"])
def test_without_a_terminal_sbatch_shows_the_job_and_says_which_flag_is_missing(
    flags: list[str],
    problem: str,
    piped: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = _script()
    shown = _answering(monkeypatch, "y\ny\n")
    if piped == "stdout":
        shown = io.StringIO()
        monkeypatch.setattr(sys, "stdout", shown)
    else:
        monkeypatch.setattr(sys, "stdin", io.StringIO("y\ny\n") if piped == "stdin" else None)
    assert main(["sbatch", "--wait", *flags, script]) == 2
    assert shown.getvalue() == _plan_of_the_preset() + "\n"
    assert capsys.readouterr().err == f"orrery sbatch: error: {problem}\n"
    assert _folders() == []


def test_a_terminal_without_standard_error_is_not_asked_at(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script()
    shown = _answering(monkeypatch, "y\ny\n")
    monkeypatch.setattr(sys, "stderr", None)
    assert main(["sbatch", "--wait", script]) == 2
    assert "[y/N]" not in shown.getvalue()
    assert _folders() == []


@pytest.mark.parametrize("flags", [[], ACCEPT])
def test_a_job_without_defaults_or_conflicts_needs_no_flag_and_allows_them(
    flags: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    script = _script("#SBATCH --time=1400-0\n", PRESET + "fidelity: modeled\n")
    assert main(["sbatch", "--wait", *flags, script]) == 0
    assert capsys.readouterr().out.endswith(RAN)


# orrery sbatch: the lab's folder


def test_sbatch_takes_the_first_folder_name_that_is_free(
    capsys: pytest.CaptureFixture[str],
) -> None:
    script = _script()
    Path("lab-1").mkdir()
    _file("mine", "lab-2")
    for name in ("lab-3", "lab-4"):
        assert main(["sbatch", "--wait", *ACCEPT, script]) == 0
        assert f"\nLab folder: {name}\n" in capsys.readouterr().out
        assert ResultDir(Path(name)).read_accounting()
    assert list(Path("lab-1").iterdir()) == []


@pytest.mark.parametrize("exists", [False, True])
def test_sbatch_runs_in_the_folder_it_is_given(
    exists: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = Path("labs") / "one"
    if exists:
        folder.mkdir(parents=True)
    assert main(["sbatch", "--wait", *ACCEPT, "--lab-dir", str(folder), _script()]) == 0
    assert f"\nLab folder: {folder}\n" in capsys.readouterr().out
    assert ResultDir(folder).read_accounting()
    assert _folders() == ["labs"]


def test_a_folder_that_cannot_be_used_is_refused_before_any_question(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    script = _script()
    shown = _answering(monkeypatch, "y\ny\n")
    assert main(["sbatch", "--wait", "--lab-dir", ".", script]) == 2
    assert shown.getvalue() == ""
    assert capsys.readouterr().err == (
        "orrery sbatch: error: cannot make a lab in .: it is not empty\n"
    )


def _stopped(problem: BaseException, monkeypatch: pytest.MonkeyPatch) -> None:
    def stop(job: ConfirmedJob, directory: Path) -> JobAccounting:
        (directory / "part").touch()
        raise problem

    monkeypatch.setattr("orrery.interfaces.cli.run_job", stop)


def test_a_run_that_cannot_write_its_files_is_an_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stopped(OSError(28, "No space left on device"), monkeypatch)
    assert main(["sbatch", "--wait", *ACCEPT, _script()]) == 2
    out, err = capsys.readouterr()
    assert out.endswith("\nLab folder: lab-1\n")
    assert err == "orrery sbatch: error: [Errno 28] No space left on device\n"


def test_an_interrupted_run_says_so_and_where_its_files_are(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _stopped(KeyboardInterrupt(), monkeypatch)
    assert main(["sbatch", "--wait", *ACCEPT, _script()]) == 130
    out, err = capsys.readouterr()
    assert out.endswith("\nLab folder: lab-1\n")
    assert err == "orrery sbatch: interrupted\n"


def test_the_labs_folder_is_shown_before_the_job_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    script = _script()
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="utf-8", newline="\n"))
    shown: list[bytes] = []

    def note(job: ConfirmedJob, directory: Path) -> JobAccounting:
        shown.append(raw.getvalue())
        raise OSError

    monkeypatch.setattr("orrery.interfaces.cli.run_job", note)
    main(["sbatch", "--wait", *ACCEPT, script])
    assert len(shown) == 1
    assert shown[0].endswith(b"\nLab folder: lab-1\n")


# orrery report


def test_report_prints_the_summary_and_writes_it_in_the_labs_folder(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["sbatch", "--wait", *ACCEPT, _script()])
    capsys.readouterr()
    assert main(["report", "lab-1"]) == 0
    out, err = capsys.readouterr()
    assert out.startswith("Jobs: 1 (1 COMPLETED)\nAccelerator time: 4,124,179 GPU-h (modeled)\n")
    assert out.endswith(f"\n\nWritten to {Path('lab-1', 'report.json')}\n")
    assert err == ""
    assert Path("lab-1/report.json").exists()


def test_report_on_a_folder_without_a_finished_lab_is_an_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    Path("empty").mkdir()
    for name, problem in (
        ("missing", "there is no such directory"),
        ("empty", "it has no accounting.json"),
    ):
        assert main(["report", name]) == 2
        out, err = capsys.readouterr()
        assert out == ""
        assert err.startswith(f"orrery report: error: {name}: {problem}")
    assert _folders() == ["empty"]


def test_report_that_cannot_be_written_is_an_error(capsys: pytest.CaptureFixture[str]) -> None:
    main(["sbatch", "--wait", *ACCEPT, _script()])
    Path("lab-1/report.json").mkdir()
    capsys.readouterr()
    assert main(["report", "lab-1"]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("orrery report: error: ")
    assert "report.json" in err


# The whole chain, each command a process of its own


def test_installed_commands_run_a_job_and_report_on_it() -> None:
    script = _script("#SBATCH --nodes=16\n#SBATCH --gpus-per-node=8\n")
    ran = _orrery("sbatch", "--wait", *ACCEPT, "--lab-dir", "\u6a21", script)
    assert (ran.returncode, ran.stderr) == (0, b"")
    assert ran.stdout.splitlines()[-2:] == [b"Submitted batch job 1", b"Job 1 ended: COMPLETED"]

    reported = _orrery("report", "\u6a21")
    assert (reported.returncode, reported.stderr) == (0, b"")
    out = reported.stdout.decode("utf-8", errors="replace").splitlines()
    assert out[0] == "Jobs: 1 (1 COMPLETED)"
    assert "Job 1 (run-1): COMPLETED" in out
    assert "  Accelerator time: 4,124,179 GPU-h (modeled)" in out
    assert any(line.startswith("    train/loss: ") and "(measured)" in line for line in out)
    assert "  Metrics from: fake runner (orrery.common.FakeRunner), which trains nothing" in out

    result = ResultDir(Path("\u6a21"))
    (accounting,) = result.read_accounting()
    assert accounting.end == pytest.approx(VirtualTime(1342.5 * 86400), rel=1e-3)
    (run,) = read_tracked_runs(result.tracking)
    assert run.finished


def test_installed_sbatch_without_flags_or_a_terminal_runs_nothing() -> None:
    done = _orrery("sbatch", "--wait", _script())
    assert done.returncode == 2
    assert done.stderr.rstrip().endswith(b"add --accept-defaults --accept-conflicts")
    assert _folders() == []


def test_commands_started_together_get_a_folder_each() -> None:
    command = [_command(), "sbatch", "--wait", *ACCEPT, _script()]
    running = [subprocess.Popen(command, stdout=subprocess.PIPE) for _ in range(3)]
    for process in running:
        process.communicate(timeout=60)
        assert process.returncode == 0
    assert _folders() == ["lab-1", "lab-2", "lab-3"]


if sys.platform != "win32":  # Windows has no pseudo-terminal that Python can open

    def _at_a_terminal(*args: str, answers: list[bytes | signal.Signals]) -> tuple[int, str]:
        """Run the installed command at a pseudo-terminal, giving each question an answer."""
        ours, theirs = os.openpty()
        process = subprocess.Popen([_command(), *args], stdin=theirs, stdout=theirs, stderr=theirs)
        os.close(theirs)
        shown, asked = b"", 0
        deadline = time.monotonic() + 60
        while select.select([ours], [], [], max(0, deadline - time.monotonic()))[0]:
            try:
                read = os.read(ours, 4096)
            except OSError:  # how Linux says that the other end is closed
                break
            if not read:
                break
            shown += read
            if shown.count(b"[y/N] ") > asked:
                answer = answers[asked]
                asked += 1
                if isinstance(answer, signal.Signals):
                    process.send_signal(answer)
                else:
                    os.write(ours, answer)
        os.close(ours)
        assert asked == len(answers)
        return process.wait(timeout=60), shown.decode().replace("\r\n", "\n")

    def test_at_a_terminal_sbatch_asks_and_runs_the_job() -> None:
        code, shown = _at_a_terminal("sbatch", "--wait", _script(), answers=[b"y\n", b"yes\n"])
        assert shown == (
            f"{_plan_of_the_preset()}\n{DEFAULTS_QUESTION}y\n{CONFLICTS_QUESTION}yes\n{RAN}"
        )
        assert code == 0

    @pytest.mark.parametrize(
        "answer", [b"n\n", b"\n", b"\x04", signal.SIGINT], ids=["no", "enter", "ctrl-d", "ctrl-c"]
    )
    def test_at_a_terminal_anything_but_yes_runs_nothing(answer: bytes | signal.Signals) -> None:
        code, shown = _at_a_terminal("sbatch", "--wait", _script(), answers=[b"y\n", answer])
        assert shown.endswith("\nNot accepted: nothing was run.\n")
        assert "Traceback" not in shown
        assert code == 3
        assert _folders() == []
