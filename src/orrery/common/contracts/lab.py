"""The lab-facing API: what box 6 (and scripts, scenarios, simulated researchers) call.

``LabAPI`` is the protocol box 4's running lab serves (T13-D8); ``FakeLab`` is its fake
(T13-D11). A request goes in three steps, as PRD §4.7 asks: ``resolve`` completes it and
mints its run ID (T13-D10), ``confirm`` takes the user's acceptance of the defaults and
conflicts it used (T13-D9), and ``submit`` takes only a confirmed job. The lab then runs
on its virtual clock, and records what happens as ``LabEvent``s and ``JobAccounting``.

Every refusal by a lab is a ``ValueError`` that changes nothing.
"""

from collections.abc import Iterable
from enum import StrEnum
from typing import ClassVar, Literal, Protocol, Self

from pydantic import Field, model_validator

from orrery.common.contracts.events import JobAccounting, JobState, LabEvent
from orrery.common.contracts.execution import CheckpointRef
from orrery.common.contracts.registry import (
    GateResult,
    ModelName,
    ModelVersion,
    ModelVersionRef,
    Stage,
)
from orrery.common.contracts.request import Infeasible, JobRequest, Origin, ResolvedJob
from orrery.common.core import Contract, JobId, NonBlank, RunId, VirtualTime


def uses_defaults(resolved: ResolvedJob) -> bool:
    """Whether any value of ``resolved`` is a documented default."""
    return Origin.DEFAULT in resolved.origins.values()


def has_conflicts(resolved: ResolvedJob) -> bool:
    """Whether the resolver relaxed any rule for ``resolved`` (only training jobs can)."""
    return resolved.kind == "training" and bool(resolved.conflicts)


class ConfirmedJob(Contract):
    """A resolved job the user accepted (PRD §4.7, T13-D9): ``submit`` takes nothing else.

    ``accept_defaults`` must be set if the job uses a default, and ``accept_conflicts`` if
    the resolver relaxed a rule; an interactive user sets them by answering, a scenario or
    script by an explicit setting. A flag the job does not need may still be set.
    """

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    resolved: ResolvedJob
    accept_defaults: bool = False
    accept_conflicts: bool = False

    @model_validator(mode="after")
    def _accepted(self) -> Self:
        if uses_defaults(self.resolved) and not self.accept_defaults:
            raise ValueError("the job uses defaults: accept them to submit it")
        if has_conflicts(self.resolved) and not self.accept_conflicts:
            raise ValueError("the resolver relaxed a rule: accept the conflict to submit it")
        return self


JobKind = Literal["training", "eval", "serving"]


class QueuedJob(Contract):
    """A job in the queue, as ``squeue`` lists it: pending, or running on its ``nodes``."""

    job_id: JobId
    run_id: RunId
    kind: JobKind
    state: JobState
    submit: VirtualTime
    start: VirtualTime | None = None
    nodes: tuple[int, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.state is JobState.PENDING:
            if self.start is not None or self.nodes:
                raise ValueError("a pending job has no start and no nodes")
        elif self.state is JobState.RUNNING:
            if self.start is None or not self.nodes:
                raise ValueError("a running job has a start and nodes")
        else:
            raise ValueError(f"a {self.state} job is not in the queue")
        if list(self.nodes) != sorted(set(self.nodes)) or any(n < 0 for n in self.nodes):
            raise ValueError("nodes are distinct, sorted and non-negative")
        return self


class NodeState(StrEnum):
    """A node's state, by ``sinfo``'s names."""

    IDLE = "idle"
    ALLOCATED = "alloc"
    DRAINED = "drain"
    DOWN = "down"


class NodeStatus(Contract):
    """One node, as ``sinfo`` shows it: its state and, allocated, the job using it."""

    node: int = Field(ge=0)
    state: NodeState
    job_id: JobId | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.state is NodeState.ALLOCATED) != (self.job_id is not None):
            raise ValueError("an allocated node has a job, and only such a node")
        return self


class SnapshotRef(Contract):
    """A snapshot the lab took: its number, from 1, and the virtual time it holds."""

    id: int = Field(ge=1)
    t: VirtualTime


class PromotionState(StrEnum):
    """Where a promotion is: its gates running, or ended with the version moved or not."""

    RUNNING = "running"
    PROMOTED = "promoted"
    REFUSED = "refused"


class Promotion(Contract):
    """A move of ``ref`` to ``stage`` the lab started at ``started`` (FR-MR-2, 3; T58-D2).

    It holds what was asked (``actor``, ``reason``, ``override``) and, once ended at
    ``ended``, its gates' results and either the promoted ``version``, whose last change is
    this move, made at the end on these gates, or the ``refusal``: a failed gate without an
    override, or what the registry refused. While running it may hold the results of the
    gates that have ended.
    """

    __hash__: ClassVar[None] = None  # its version holds a run record

    id: int = Field(ge=1)
    ref: ModelVersionRef
    stage: Stage
    actor: NonBlank
    reason: NonBlank
    override: bool = False
    started: VirtualTime
    state: PromotionState = PromotionState.RUNNING
    ended: VirtualTime | None = None
    gates: tuple[GateResult, ...] = ()
    version: ModelVersion | None = None
    refusal: NonBlank | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.state is PromotionState.RUNNING:
            if self.ended is not None or self.version is not None or self.refusal is not None:
                raise ValueError("a running promotion has no end, version or refusal")
            return self
        if self.ended is None or self.ended < self.started:
            raise ValueError("an ended promotion ends no earlier than it started")
        if self.state is PromotionState.REFUSED:
            if self.refusal is None or self.version is not None:
                raise ValueError("a refused promotion has a refusal and no version")
            return self
        version = self.version
        if version is None or self.refusal is not None:
            raise ValueError("a promoted version is given, with no refusal")
        if version.ref != self.ref or not version.history:
            raise ValueError(f"the version given is not {self.ref} moved")
        change = version.history[-1]
        failed = any(not gate.passed for gate in self.gates)
        if (change.to_stage, change.actor, change.t, change.reason, change.gates) != (
            self.stage,
            self.actor,
            self.ended,
            self.reason,
            self.gates,
        ) or change.overridden != (self.override and failed):
            raise ValueError("the version's last change is not this promotion")
        return self


class LabAPI(Protocol):
    """A running lab, as box 6 drives it (T13-D8). Checked by ``check_lab_api``."""

    def resolve(self, request: JobRequest) -> ResolvedJob | Infeasible:
        """Complete ``request`` for this lab, under a run ID minted now (T13-D10).

        A resolution never submitted leaves its run ID unused: IDs are never reused.
        """
        ...

    def confirm(
        self,
        resolved: ResolvedJob,
        *,
        accept_defaults: bool = False,
        accept_conflicts: bool = False,
    ) -> ConfirmedJob:
        """The user's acceptance of ``resolved``; refused unless it covers what the job uses."""
        ...

    def submit(self, job: ConfirmedJob) -> JobId:
        """Queue ``job`` now, under the next job ID, and start it if nodes are free.

        Refused for a resolution this lab did not make, one already submitted, and one
        asking for more nodes than the lab has.
        """
        ...

    def cancel(self, job_id: JobId) -> None:
        """End a pending or running job now, ``CANCELLED``. Refused for any other job."""
        ...

    def queue(self) -> tuple[QueuedJob, ...]:
        """Every pending or running job, by job ID."""
        ...

    def nodes(self) -> tuple[NodeStatus, ...]:
        """Every node of the lab's cluster, by number."""
        ...

    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        """The accounting of each job in ``job_ids`` (every job if none), by job ID, as of now.

        Refused for a job the lab does not have.
        """
        ...

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        """Every event from ``seq`` ``since`` on, in order."""
        ...

    def now(self) -> VirtualTime:
        """The virtual clock's time."""
        ...

    def run_until(self, t: VirtualTime) -> None:
        """Advance the clock to ``t``, running the lab on the way. Refused for a past time."""
        ...

    def pause(self) -> None:
        """Hold the clock where it is until the next ``run_until``. Pausing twice does nothing."""
        ...

    def inject_failure(self, node: int) -> None:
        """Fail ``node`` now (FR-RL-1): its job fails and restarts from its last checkpoint.

        Refused for a node the cluster does not have, or one already down.
        """
        ...

    def snapshot(self) -> SnapshotRef:
        """Snapshot the lab's state now."""
        ...

    def register(
        self,
        name: ModelName,
        run_id: RunId,
        actor: str,
        *,
        checkpoint: CheckpointRef | None = None,
        parent: ModelVersionRef | None = None,
    ) -> ModelVersion:
        """Register a training run's checkpoint as the next version of ``name`` (T13-D4).

        The lineage is the run's: its proxy model, the ``DataRecord``s and last checkpoint
        its ``JobEnded`` event carries, its ``RunRecord``, and ``parent``. ``checkpoint``
        defaults to the last one; another must be one the run's events record. A run that
        failed, was cancelled or timed out is registered as one that completed: its end
        carries the data it read, whatever its state (T59-D1). Registered now, by ``actor``.
        Refused for a run the lab does not have, one that has not ended, one that is not a
        training run with a proxy, a checkpoint the run did not save (so any, for a run that
        saved none), and what the registry refuses (T13-D29, T59-D3).
        """
        ...

    def promote(
        self,
        ref: ModelVersionRef,
        stage: Stage,
        actor: str,
        reason: str,
        *,
        override: bool = False,
    ) -> Promotion:
        """Start moving ``ref`` to ``stage`` now, running its gates on ``ref``'s checkpoint.

        Gives the promotion as it is now; ``promotion`` reads it as the clock runs on. It
        ends promoted, the move recording the gate results, unless a gate failed and there
        is no ``override``, or the registry refuses the move as it ends; with every gate
        passed nothing is overridden (FR-MR-2, 3).
        Refused, before any gate runs, for a version not registered, the stage it is in, a
        blank actor or reason, and a version with a promotion running (T58-D1 to T58-D3).
        Box 4's release module runs the gates as eval jobs on the clock (T2-D9).
        """
        ...

    def promotion(self, number: int) -> Promotion:
        """The promotion numbered ``number``, as of now. Refused for one the lab did not start."""
        ...
