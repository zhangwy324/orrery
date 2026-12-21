"""What happened in the lab: job and node events, and each job's accounting (GAP-1).

Box 4 records an event for every change to a job or a node of its one cluster (a lab
has one, so a node is its number), on the virtual clock, and
keeps a ``JobAccounting`` record per job in Slurm's ``sacct`` terms (FR-SCH-3). Both go
into a scenario's result directory (``ResultDir``), which box 5 renders. Job states use
Slurm's names (FR-IF-1). Serving, autoscaler and rollout events come with their epics.
"""

import itertools
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from orrery.common.contracts.execution import CheckpointRef, DataRecord, EvalResult, JobFailure
from orrery.common.contracts.hardware import Component, Placement
from orrery.common.core import (
    Contract,
    Dimension,
    JobId,
    NonBlank,
    Provenance,
    RunId,
    Value,
    VirtualTime,
)


class JobState(StrEnum):
    """A job's state, by Slurm's names (``squeue``, ``sacct``)."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    TIMEOUT = "TIMEOUT"
    PREEMPTED = "PREEMPTED"
    NODE_FAIL = "NODE_FAIL"

    @property
    def ended(self) -> bool:
        """Whether a job in this state is done: every state but pending and running."""
        return self not in (JobState.PENDING, JobState.RUNNING)


class FailureCause(StrEnum):
    """Why a node, and any job on it, failed: drawn from the fleet's MTBFs, or injected
    (FR-RL-1). A real job failing on its own has its ``JobFailure`` reason instead (T57-D1).
    """

    MTBF = "mtbf"
    INJECTED = "injected"


class _Event(Contract):
    """What every event has: its place ``seq`` in the lab's events, from 0, and its time."""

    seq: int = Field(ge=0)
    t: VirtualTime


class _JobEvent(_Event):
    job_id: JobId
    run_id: RunId


class JobSubmitted(_JobEvent):
    """A job entered the queue. Its resolved request is in its run's ``RunRecord``."""

    kind: Literal["job_submitted"] = "job_submitted"


class JobStarted(_JobEvent):
    """A job was allocated ``placement`` and started."""

    kind: Literal["job_started"] = "job_started"
    placement: Placement


class JobCheckpointed(_JobEvent):
    """A job saved a checkpoint: ``checkpoint`` is the proxy's, none for a Modeled job."""

    kind: Literal["job_checkpointed"] = "job_checkpointed"
    checkpoint: CheckpointRef | None = None

    @model_validator(mode="after")
    def _own(self) -> Self:
        _own_checkpoint(self.run_id, self.checkpoint)
        return self


class JobFailed(_JobEvent):
    """A job failed (FR-RL-2): its cause, the failing component and node, and the work lost.

    ``cause`` is a ``FailureCause``, or a real job's ``JobFailure`` reason (``oom``,
    ``crash``) when it failed on its own (T57-D1); such a failure names no component or
    node (T57-D2). ``lost_work`` is the accelerator time since the job's last checkpoint,
    which the restart repeats (FR-RL-3, T57-D4); ``node`` is none for a failure no node
    caused.
    """

    kind: Literal["job_failed"] = "job_failed"
    cause: FailureCause | JobFailure
    component: Component | None = None
    node: int | None = Field(default=None, ge=0)
    lost_work: Value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if isinstance(self.cause, JobFailure) and (
            self.component is not None or self.node is not None
        ):
            raise ValueError(
                f"a job failing on its own ({self.cause.value}) names no component or node"
            )
        _accelerator_time(self.lost_work, "lost work")
        return self


class JobRestarted(_JobEvent):
    """A failed job started again on ``placement``, from ``checkpoint`` if any."""

    kind: Literal["job_restarted"] = "job_restarted"
    placement: Placement
    checkpoint: CheckpointRef | None = None

    @model_validator(mode="after")
    def _own(self) -> Self:
        _own_checkpoint(self.run_id, self.checkpoint)
        return self


class JobEnded(_JobEvent):
    """A job ended in ``state``, with what it leaves for the registry and gates (T13-D4).

    ``checkpoint`` is its last saved one, ``data`` the ``DataRecord``s it read, whatever
    its state (T59-D1), and ``eval_result`` an eval job's result: none for a job that left
    none, so none at all for a job that never started. A job given up on after failing on
    its own ends ``FAILED``, whatever its reason (T57-D3).
    """

    kind: Literal["job_ended"] = "job_ended"
    state: JobState
    checkpoint: CheckpointRef | None = None
    data: tuple[DataRecord, ...] = ()
    eval_result: EvalResult | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not self.state.ended:
            raise ValueError(f"a job does not end {self.state}")
        _own_checkpoint(self.run_id, self.checkpoint)
        if self.eval_result is not None and self.eval_result.run_id != self.run_id:
            raise ValueError(f"the eval result is {self.eval_result.run_id}'s, not {self.run_id}'s")
        return self


class _NodeEvent(_Event):
    node: int = Field(ge=0)


class NodeFailed(_NodeEvent):
    """A node went down: its failing component and why."""

    kind: Literal["node_failed"] = "node_failed"
    cause: FailureCause
    component: Component


class NodeDrained(_NodeEvent):
    """A node was taken out of service, so no job is placed on it, for ``reason``."""

    kind: Literal["node_drained"] = "node_drained"
    reason: NonBlank


class NodeResumed(_NodeEvent):
    """A node came back into service."""

    kind: Literal["node_resumed"] = "node_resumed"


LabEvent = Annotated[
    JobSubmitted
    | JobStarted
    | JobCheckpointed
    | JobFailed
    | JobRestarted
    | JobEnded
    | NodeFailed
    | NodeDrained
    | NodeResumed,
    Field(discriminator="kind"),
]
"""One thing that happened in the lab, told apart by ``kind``."""


def _own_checkpoint(run_id: RunId, checkpoint: CheckpointRef | None) -> None:
    if checkpoint is not None and checkpoint.run_id != run_id:
        raise ValueError(f"the checkpoint is {checkpoint.run_id}'s, not {run_id}'s")


def _accelerator_time(value: Value, what: str) -> None:
    """Accelerator time on virtual GPUs: non-negative, and Modeled."""
    if value.unit.dimension is not Dimension.ACCELERATOR_TIME or value.magnitude < 0:
        raise ValueError(f"{what} is a non-negative accelerator time, not {value.unit}")
    if value.provenance is not Provenance.MODELED:
        raise ValueError(f"{what} on virtual GPUs is Modeled")


type JobEvent = JobSubmitted | JobStarted | JobCheckpointed | JobFailed | JobRestarted | JobEnded
_JOB_EVENTS = (JobSubmitted, JobStarted, JobCheckpointed, JobFailed, JobRestarted, JobEnded)
_RUNNING = {"job_started", "job_restarted", "job_checkpointed", "job_failed"}


class EventLog(Contract):
    """A lab's events in order: each ``seq`` one more than the last, from 0, times never back.

    Each job's events tell one story: submitted first, once, under one run ID; started once,
    before any checkpoint, failure or restart; after a failure only a restart or its end,
    not completed; ended last, once, and only cancelled, leaving nothing, if it never
    started. A job started but not ended is still running, or waiting to restart.
    """

    events: tuple[LabEvent, ...] = ()

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        for seq, event in enumerate(self.events):
            if event.seq != seq:
                raise ValueError(f"event {seq} has seq {event.seq}")
        for before, after in itertools.pairwise(self.events):
            if after.t < before.t:
                raise ValueError(f"event {after.seq} is earlier than event {before.seq}")
        jobs: dict[JobId, list[JobEvent]] = {}
        for event in self.events:
            if isinstance(event, _JOB_EVENTS):
                jobs.setdefault(event.job_id, []).append(event)
        for job_id, story in jobs.items():
            _check_story(job_id, story)
        return self

    def of_job(self, job_id: JobId) -> tuple[JobEvent, ...]:
        """The job's events, in order."""
        return tuple(e for e in self.events if isinstance(e, _JOB_EVENTS) and e.job_id == job_id)

    def ended(self) -> tuple[JobEnded, ...]:
        """Every job's end, in order."""
        return tuple(e for e in self.events if isinstance(e, JobEnded))


def _check_story(job_id: JobId, story: list[JobEvent]) -> None:
    first, *rest = story
    if not isinstance(first, JobSubmitted):
        raise ValueError(f"job {job_id}'s first event is {first.kind}, not its submission")
    runs = {e.run_id for e in story}
    if len(runs) != 1:
        raise ValueError(f"job {job_id}'s events name several runs: {sorted(runs)}")
    started = failed = ended = False
    for event in rest:
        kind = event.kind
        if ended:
            raise ValueError(f"job {job_id} has a {kind} event after it ended")
        if kind == "job_submitted":
            raise ValueError(f"job {job_id} is submitted twice")
        if kind == "job_started":
            if started:
                raise ValueError(f"job {job_id} starts twice: a second start is a restart")
            started = True
        elif kind in _RUNNING and not started:
            raise ValueError(f"job {job_id} has a {kind} event before it started")
        if failed and kind not in ("job_restarted", "job_ended"):
            raise ValueError(f"job {job_id} has a {kind} event before it restarts")
        if kind == "job_restarted":
            if not failed:
                raise ValueError(f"job {job_id} restarts without failing")
            failed = False
        if kind == "job_failed":
            failed = True
        if isinstance(event, JobEnded) and not started:
            if event.state is not JobState.CANCELLED:
                raise ValueError(f"job {job_id} ends {event.state} without starting")
            if event.checkpoint is not None or event.data or event.eval_result is not None:
                raise ValueError(f"job {job_id} never started, so leaves nothing at its end")
        if isinstance(event, JobEnded) and failed and event.state is JobState.COMPLETED:
            raise ValueError(f"job {job_id} completes without restarting after its failure")
        ended = kind == "job_ended"


class JobAccounting(Contract):
    """One job's accounting, as ``sacct`` reports it (FR-SCH-3, T13-D6).

    ``submit``, ``start`` and ``end`` are virtual times: no start for a job that never
    ran, no end for one not done; a pending job has neither (unless it failed and waits to
    restart, so has started), a running one no end, an ended one an end. ``accelerators``
    is its allocation's count and ``accelerator_time`` the accelerator time it was charged,
    a Modeled Value (virtual GPUs), failures' lost work included. ``restarts`` and
    ``failures`` count its restart and failure events.
    """

    job_id: JobId
    run_id: RunId
    state: JobState
    submit: VirtualTime
    start: VirtualTime | None = None
    end: VirtualTime | None = None
    accelerators: int = Field(default=0, ge=0)
    accelerator_time: Value
    restarts: int = Field(default=0, ge=0)
    failures: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        waiting = self.failures > self.restarts  # failed, and waiting to restart
        if self.state is JobState.PENDING and self.start is not None and not waiting:
            raise ValueError("a pending job has not started, unless it waits to restart")
        if self.state is JobState.RUNNING and self.start is None:
            raise ValueError("a running job has started")
        if self.state.ended != (self.end is not None):
            raise ValueError(f"a {self.state} job {'has' if self.state.ended else 'has no'} end")
        if self.start is not None and self.start < self.submit:
            raise ValueError("a job starts after it is submitted")
        began = self.submit if self.start is None else self.start
        if self.end is not None and self.end < began:
            raise ValueError("a job ends after it starts")
        if (self.start is None) != (self.accelerators == 0):
            raise ValueError("a job that started has accelerators, and only such a job")
        _accelerator_time(self.accelerator_time, "accelerator time")
        return self

    @property
    def queue_wait(self) -> float | None:
        """Seconds from submission to start; none for a job that never started."""
        return None if self.start is None else self.start - self.submit

    @property
    def elapsed(self) -> float | None:
        """Seconds from start to end; none for a job not both started and ended."""
        if self.start is None or self.end is None:
            return None
        return self.end - self.start
