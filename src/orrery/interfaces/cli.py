"""The ``orrery`` command.

Each subcommand has a parser and a function that runs it and returns its exit code. What the
user asked for goes to standard output, and so do ``sbatch``'s preview and questions; errors go
to standard error.
"""

import argparse
import io
import os
import sys
import textwrap
from collections.abc import Iterator, Sequence
from itertools import count
from pathlib import Path

from orrery.common import (
    ConfigError,
    ConfirmedJob,
    Infeasible,
    JobState,
    Origin,
    ResolvedTrainingJob,
    ResultDir,
    TrainingJobRequest,
    load_config,
)
from orrery.interfaces.batch_script import BatchScriptError, read_batch_script
from orrery.interfaces.plan_text import infeasible_text, plan_text
from orrery.lab import FIRST_RUN_ID, PresetResolver, check_lab_directory, run_job
from orrery.results import render

_UNMET = 1
"""The request cannot be met, or its job did not complete: an answer, not an error. Slurm's
``sbatch --wait`` exits with it too for a job that a signal ended, as a time limit does."""
_ERROR = 2
"""The command could not do what was asked; argparse exits with it for wrong usage too."""
_DECLINED = 3
"""The user did not accept the job, so it was not run."""
_INTERRUPTED = 130
"""What a shell gives for a command that Ctrl-C ended."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``orrery`` command on ``argv`` (by default the process's), and return its exit
    code. Wrong usage and ``--help`` raise ``SystemExit``, as argparse does."""
    _escape_what_the_encoding_lacks()
    args = _parser().parse_args(argv)
    if sys.stdout is None:  # it was closed (``>&-``), and print would drop everything
        return _fail(args.command, "standard output is closed")
    try:
        code: int = args.run(args)
        sys.stdout.flush()
    except OSError as e:  # the output cannot be written: a full disk, a reader that left
        # What is still buffered would fail again, with a traceback, as Python exits.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return _fail(args.command, str(e))
    except KeyboardInterrupt:
        print(f"orrery {args.command}: interrupted", file=sys.stderr)
        return _INTERRUPTED
    return code


def _escape_what_the_encoding_lacks() -> None:
    """Print a name that standard output cannot encode, as on a Windows pipe, with escapes."""
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(  # pyright: ignore[reportUnknownMemberType]
            errors="backslashreplace"
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orrery", description="Simulate a frontier AI lab on one machine."
    )
    commands = parser.add_subparsers(
        title="commands", dest="command", metavar="<command>", required=True
    )
    plan = commands.add_parser(
        "plan",
        help="show how a training request would be completed, and what it would cost",
        description="Show how a training request would be completed: every value and where it "
        "came from, the estimated time, memory and cost, and any rule that had to give way. "
        "Runs nothing.",
        epilog="Exit status: 0 if the request can be met, 1 if it cannot (the nearest request "
        "that can is shown), 2 for an error.",
    )
    plan.add_argument("request", type=Path, metavar="request.yaml", help="the request file")
    plan.set_defaults(run=_plan)

    sbatch = commands.add_parser(
        "sbatch",
        help="run a batch script's job in a simulated lab",
        description="Run a batch script's training job in a new simulated lab, on its virtual "
        "clock, and wait for it to end. First shows the completed request, as `orrery plan` "
        "does, and asks you to accept the defaults it uses and any rule that had to give way.",
        epilog="Exit status: 0 if the job completed, 1 if it ended any other way or the request "
        "cannot be met, 2 for an error, 3 if you did not accept the job, 130 if interrupted. "
        "`orrery report` summarizes the lab folder afterwards.",
    )
    sbatch.add_argument("script", type=Path, metavar="job.sh", help="the batch script")
    sbatch.add_argument(
        "-W",
        "--wait",
        action="store_true",
        help="wait for the job to end (needed: jobs cannot run in the background yet)",
    )
    sbatch.add_argument(
        "--lab-dir",
        type=Path,
        metavar="DIR",
        help="the folder for the lab's files, which must be empty or not exist yet "
        "(default: a new one here, the first free of lab-1, lab-2, ...)",
    )
    sbatch.add_argument(
        "--accept-defaults",
        action="store_true",
        help="accept the defaults the job uses, without being asked",
    )
    sbatch.add_argument(
        "--accept-conflicts",
        action="store_true",
        help="accept the rules that had to give way, without being asked",
    )
    sbatch.set_defaults(run=_sbatch)

    report = commands.add_parser(
        "report",
        help="summarize what happened in a finished lab",
        description="Summarize what happened in a finished lab: each job's state, times, "
        "accelerator time and tracked metrics. Also writes them to report.json in the folder.",
        epilog="Exit status: 0 if the report was made, however the jobs ended, 2 for an error.",
    )
    report.add_argument("lab", type=Path, metavar="DIR", help="the lab's folder")
    report.set_defaults(run=_report)
    return parser


def _plan(args: argparse.Namespace) -> int:
    path: Path = args.request
    try:
        request = load_config(path, TrainingJobRequest)
    except ConfigError as e:
        return _fail("plan", str(e))
    try:
        resolved = PresetResolver().resolve(request, FIRST_RUN_ID)
    except ValueError as e:
        return _fail("plan", f"{path}: {e}")
    if isinstance(resolved, Infeasible):
        print(infeasible_text(resolved))
        return _UNMET
    assert isinstance(resolved, ResolvedTrainingJob)  # as its request is for training
    print(plan_text(resolved))
    return 0


def _sbatch(args: argparse.Namespace) -> int:
    if not args.wait:
        return _fail(
            "sbatch",
            "a job cannot run in the background yet: add --wait, to run it and wait for it to end",
        )
    script: Path = args.script
    try:
        request = read_batch_script(script)
    except BatchScriptError as e:
        return _fail("sbatch", str(e))
    try:
        resolved = PresetResolver().resolve(request, FIRST_RUN_ID)
    except ValueError as e:
        return _fail("sbatch", f"{script}: {e}")
    if isinstance(resolved, Infeasible):
        print(infeasible_text(resolved))
        return _UNMET
    assert isinstance(resolved, ResolvedTrainingJob)  # as its request is for training

    lab_dir: Path | None = args.lab_dir
    try:  # before the questions, so that nobody answers them for nothing
        check_lab_directory(
            lab_dir or next(path for path in _default_folders() if not os.path.lexists(path))
        )
    except ValueError as e:
        return _fail("sbatch", str(e))

    # Flushed, here and below, so that output that cannot be written stops the job from running.
    print(plan_text(resolved), flush=True)
    unaccepted = _unaccepted(resolved, args)
    if unaccepted and not _at_a_terminal():
        return _fail(
            "sbatch",
            f"this job {' and '.join(unaccepted.values())}. There is no terminal to ask at: "
            f"to accept that, add {' '.join(unaccepted)}",
        )
    for what in unaccepted.values():
        if not _accepts(what):
            print("Not accepted: nothing was run.")
            return _DECLINED
    job = ConfirmedJob(resolved=resolved, accept_defaults=True, accept_conflicts=True)

    directory = lab_dir or _new_folder()
    print(f"\nLab folder: {directory}", flush=True)
    try:
        accounting = run_job(job, directory)
    except (ValueError, OSError) as e:
        return _fail("sbatch", str(e))
    print(f"Submitted batch job {accounting.job_id}")
    print(f"Job {accounting.job_id} ended: {accounting.state}")
    return 0 if accounting.state is JobState.COMPLETED else _UNMET


def _unaccepted(job: ResolvedTrainingJob, args: argparse.Namespace) -> dict[str, str]:
    """What the user has yet to accept about ``job``, by the flag that accepts it."""
    unaccepted: dict[str, str] = {}
    # Named as in a request file, which sets the target's resources under ``target``.
    defaults = [
        path.replace("resources.", "target.")
        for path, origin in job.origins.items()
        if origin is Origin.DEFAULT
    ]
    if defaults and not args.accept_defaults:
        unaccepted["--accept-defaults"] = f"uses defaults for {', '.join(defaults)}"
    if job.conflicts and not args.accept_conflicts:
        rules = ", ".join(conflict.rule for conflict in job.conflicts)
        unaccepted["--accept-conflicts"] = f"has conflicts, relaxing {rules}"
    return unaccepted


def _at_a_terminal() -> bool:
    """Whether someone can see a question and answer it."""
    if sys.stdin is None or sys.stderr is None:  # closed: ``input`` needs all three streams
        return False
    return sys.stdin.isatty() and sys.stdout.isatty()


def _accepts(what: str) -> bool:
    """Ask the user to accept ``what`` the job does. Only a yes is one."""
    question = textwrap.fill(f"This job {what}. Accept? [y/N]", 100)
    try:
        # Not input's own prompt, which goes to standard error. It flushes what is printed here.
        print(f"\n{question} ", end="")
        return input().strip().lower() in ("y", "yes")
    except (EOFError, KeyboardInterrupt, UnicodeDecodeError):
        print()  # the cursor is still beside the question
        return False


def _default_folders() -> Iterator[Path]:
    return (Path(f"lab-{n}") for n in count(1))


def _new_folder() -> Path:
    """Create the first of the default folders that does not exist yet.

    Creating it is what claims it, so commands started together get one each.
    """
    for path in _default_folders():
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path
    raise AssertionError("the names never run out")


def _report(args: argparse.Namespace) -> int:
    lab: Path = args.lab
    try:
        text = render(ResultDir(lab), lab)
    except (ConfigError, OSError) as e:
        return _fail("report", str(e))
    print(text)
    print(f"\nWritten to {lab / 'report.json'}")
    return 0


def _fail(command: str, problem: str) -> int:
    print(f"orrery {command}: error: {problem}", file=sys.stderr)
    return _ERROR
