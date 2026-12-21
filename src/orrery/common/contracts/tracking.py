"""Experiment tracking: runs, their config, the Values they log by step, and artifacts.

The tracker mirrors the Weights & Biases API (T10-D7): ``tracker.init(record, project)``
starts a tracked run, which logs Values by step with ``log``, records files with
``log_artifact`` and ends with ``finish``. Its config is the ``RunRecord``'s, so the run's
seed, software and host reach box 5 at the start (NFR-1). Keys are free-form, W&B style
(``train/loss``), unlike metric names. A run on the virtual clock stamps each log with a
``VirtualTime``; a detached run (T1-D4) logs by step alone.

Only the box that owns the clock logs (T10-D5): box 3 hands its Measured values, tagged
with the step and progress they were measured at, to box 4 through its ``RunnerHandle``,
and box 4 stamps their virtual time and logs them.
"""

import re
from collections.abc import Mapping
from typing import Protocol, Self

from pydantic import Field, model_validator

from orrery.common.contracts.runrecord import RunRecord
from orrery.common.core import Contract, NonBlank, Value, VirtualTime


class LoggedValue(Contract):
    """One Value a run logged under one key: its ``step`` and, on the clock, its time ``t``."""

    step: int = Field(ge=0)
    t: VirtualTime | None
    value: Value


class ArtifactRef(Contract):
    """A file a run recorded: its ``name``, and its ``path`` in the run's artifacts folder.

    ``path`` is relative, with ``/`` between parts, and names the same file inside the
    folder on Windows and POSIX: each part is ASCII letters, digits, ``_``, ``-``, ``.`` and
    spaces, starting and ending with a letter, digit, ``_`` or ``-`` (so no ``.``, ``..``,
    empty part, absolute path, drive, colon or backslash, and nothing Windows trims), and
    is no Windows device name (``NUL``, ``com1.txt``) (T10-D21). Paths differing only in
    case name one file on Windows. The file itself is at
    ``LabDir(lab).run(run_id).artifacts / path``; the tracker keeps only the reference.
    """

    name: NonBlank
    path: NonBlank

    @model_validator(mode="after")
    def _inside(self) -> Self:
        for part in self.path.split("/"):
            device = part.split(".")[0].rstrip(" ").upper()
            if not _PATH_PART.fullmatch(part) or device in _DEVICES:
                raise ValueError(f"artifact path {self.path!r} is not a portable path in the run")
        return self


_PATH_PART = re.compile(r"[A-Za-z0-9_-]([A-Za-z0-9_. -]*[A-Za-z0-9_-])?")
_DEVICES = frozenset(
    {"CON", "PRN", "AUX", "NUL"} | {f"{port}{n}" for port in ("COM", "LPT") for n in range(10)}
)


class TrackedRun(Protocol):
    """One run being tracked, as ``Tracker.init`` returns it (T10-D7).

    Every refusal raises ``ValueError`` and records nothing.
    """

    @property
    def record(self) -> RunRecord:
        """The record the run was started with: its ID, seed, software, config and host."""
        ...

    @property
    def project(self) -> str:
        """The project the run belongs to."""
        ...

    @property
    def finished(self) -> bool:
        """Whether ``finish`` has been called."""
        ...

    def log(self, values: Mapping[str, Value], step: int, t: VirtualTime | None) -> None:
        """Record ``values``, each under its key, at ``step`` and, on the clock, time ``t``.

        Keys are ``NonBlank``; ``values`` is not empty. ``step`` is an ``int`` of at least 0
        and never below the run's latest step; several logs may share a step, but a key at
        most once per step. ``t`` has no default: a run's first log decides whether it is on
        the clock (a time) or detached (``None``), and every later log must agree. Times are
        ordered per key, never earlier than that key's latest, so box 4 may log its own
        values at the clock's time beside Measured ones it stamped ahead (T10-D5, T10-D18).
        Refused, as a whole, if any part is; and once the run is finished.
        """
        ...

    def log_artifact(self, name: str, path: str) -> None:
        """Record the file at ``path`` in the run's artifacts folder as ``name``.

        ``name`` and ``path`` must make an ``ArtifactRef``, and ``name`` must be new to the
        run. Refused once the run is finished.
        """
        ...

    def history(self, key: str) -> tuple[LoggedValue, ...]:
        """Every Value logged under ``key``, in the order logged; empty for a key never logged."""
        ...

    def artifacts(self) -> tuple[ArtifactRef, ...]:
        """Every artifact recorded, in the order recorded."""
        ...

    def finish(self) -> None:
        """End the run; it can still be read. Finishing a finished run does nothing."""
        ...


class Tracker(Protocol):
    """Where runs are tracked: box 5 provides it, ``InMemoryTracker`` is the fake (T10-D8).

    Checked by ``check_tracker``.
    """

    def init(self, record: RunRecord, project: str) -> TrackedRun:
        """Start tracking the run ``record`` describes, in ``project`` (``NonBlank``).

        Raises ``ValueError`` if the tracker already tracks a run with that ID, or for a
        blank project.
        """
        ...
