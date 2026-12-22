"""Runs one training job, alone, in a lab of its own, and leaves its result directory.

``FakeLab`` stands in for the lab. The job runs on its target's cluster, through box 3's runner
and box 5's tracker, on the virtual clock.
"""

import os
import sys
from pathlib import Path

from orrery.common import (
    ConfirmedJob,
    FakeLab,
    IdMinter,
    JobAccounting,
    ResultDir,
    VirtualTime,
)
from orrery.execution import FakeRunner
from orrery.lab.resolver import PresetResolver
from orrery.results import FileTracker

FIRST_RUN_ID = IdMinter().run()
"""The run ID a new lab gives the first job it resolves: resolve a job for ``run_job`` under it."""

_END_OF_TIME = VirtualTime(sys.float_info.max)


def run_job(job: ConfirmedJob, directory: Path) -> JobAccounting:
    """Run ``job`` to its end in a new lab in ``directory``; its accounting then.

    ``job`` is a training job as ``PresetResolver`` resolves it under ``FIRST_RUN_ID``, so it can
    be shown and accepted before there is a lab. The lab resolves its request again, and runs it
    only if the answer is the same. ``directory`` is created if it is missing.

    When it returns, ``directory`` is a ``ResultDir`` with the job's run, its events, its
    accounting and the tracker's files. The accounting's ``state`` says how the job ended: a job
    that ran out of time or failed is a result, not an error.

    ``ValueError``, with nothing written, refuses a job that is not a training job, one that
    resolves differently now, and a ``directory`` that ``check_lab_directory`` refuses: a second
    lab would write over the first one's files. ``OSError`` is raised for files that cannot be
    written. If that, or an interrupt, stops a run part way, ``directory`` keeps what the run had
    written, without a whole ``events.jsonl`` and ``accounting.json``, which are written last;
    not being empty, it cannot be used for another run.
    """
    resolved = job.resolved
    if resolved.kind != "training":
        raise ValueError(f"only a training job can run in a lab of its own, not {resolved.kind}")
    resolver = PresetResolver()
    if resolver.resolve(resolved.request, FIRST_RUN_ID) != resolved:
        raise ValueError(
            "a new lab would not resolve the job as it was accepted: resolve it again, "
            f"as {FIRST_RUN_ID}"
        )
    check_lab_directory(directory)
    directory.mkdir(parents=True, exist_ok=True)
    # Again, now that it exists: ``new/../lab-1`` is lab-1 only once ``new`` has been made.
    check_lab_directory(directory)
    result = ResultDir(directory)
    lab = FakeLab(
        resolved.target.cluster,
        result,
        resolver=resolver,
        runner=FakeRunner(result),
        tracker=FileTracker(result.tracking),
    )
    lab.resolve(resolved.request)
    lab.submit(job)  # refuses a job that is not the one just resolved
    # The lab moves from one event to the next, so with this job alone it stops working when
    # the job ends. Stepping the clock would add rounding at each step to the times recorded.
    lab.run_until(_END_OF_TIME)
    (accounting,) = lab.accounting()
    assert accounting.state.ended, "a training job has finite work and nothing to wait for"
    lab.write_results(result)
    return accounting


def check_lab_directory(directory: Path) -> None:
    """Refuse a directory that ``run_job`` would refuse, and create nothing.

    It lets a user know before they are asked to accept a job. ``ValueError``, whose text is
    written for the user, if ``directory`` is not empty, if it or a folder above it is not a
    directory, or if this user may not write there.
    """
    problem = f"cannot make a lab in {directory}: "
    place = directory.absolute()
    # ``lexists``, so that a link to nowhere counts as something in the way.
    found = next((path for path in (place, *place.parents) if os.path.lexists(path)), place)
    if not found.is_dir():
        raise ValueError(f"{problem}it, or a folder above it, is not a directory")
    if not os.access(found, os.W_OK | os.X_OK):
        raise ValueError(f"{problem}no permission to write in {found}")
    if found == place and any(place.iterdir()):
        raise ValueError(f"{problem}it is not empty")
