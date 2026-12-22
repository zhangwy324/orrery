"""The ``orrery`` command.

Each subcommand has a parser and a function that runs it and returns its exit code. What the
user asked for goes to standard output, errors to standard error.
"""

import argparse
import io
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from orrery.common import (
    ConfigError,
    Infeasible,
    ResolvedTrainingJob,
    RunId,
    TrainingJobRequest,
    load_config,
)
from orrery.interfaces.plan_text import infeasible_text, plan_text
from orrery.lab import PresetResolver

_INFEASIBLE = 1
"""``plan``'s answer is no. Apart from ``_ERROR``, so that a script can tell them apart."""
_ERROR = 2
"""The command could not do what was asked; argparse exits with it for wrong usage too."""


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``orrery`` command on ``argv`` (by default the process's), and return its exit
    code. Wrong usage and ``--help`` raise ``SystemExit``, as argparse does."""
    # A name the output's encoding lacks, such as on a Windows pipe, is escaped, not a crash.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(  # pyright: ignore[reportUnknownMemberType]
            errors="backslashreplace"
        )
    args = _parser().parse_args(argv)
    try:
        code: int = args.run(args)
        sys.stdout.flush()
    except OSError as e:  # a full disk, or a reader that left
        # What is still buffered would fail again, with a traceback, as Python exits.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return _fail(args.command, f"cannot write the output: {e.strerror or e}")
    return code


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
    return parser


def _plan(args: argparse.Namespace) -> int:
    path: Path = args.request
    try:
        request = load_config(path, TrainingJobRequest)
    except ConfigError as e:
        return _fail("plan", str(e))
    try:
        # Nothing runs, so the ID only fills its field; the plan does not show it.
        resolved = PresetResolver().resolve(request, RunId("run-1"))
    except ValueError as e:
        return _fail("plan", f"{path}: {e}")
    if isinstance(resolved, Infeasible):
        print(infeasible_text(resolved))
        return _INFEASIBLE
    assert isinstance(resolved, ResolvedTrainingJob)  # as its request is for training
    print(plan_text(resolved))
    return 0


def _fail(command: str, problem: str) -> int:
    print(f"orrery {command}: error: {problem}", file=sys.stderr)
    return _ERROR
