"""A stand-in for box 4's running lab: first in, first out on whole nodes.

It is just enough of a lab for boxes 5 and 6 to run against. Its rules, all fake and illustrative:

- A job asks for its ``Resources`` nodes (an eval or serving job, which has none yet,
  for one node) and runs on the lowest-numbered free ones, strictly in job-ID
  order: a job waits while an earlier one cannot start.
- A training job's work is its target estimate's failure-free time; an eval's
  ``EVAL_SECONDS_PER_STEP`` per step; a serving job runs until cancelled. A job past its
  time limit, counted from its first start, ends ``TIMEOUT``.
- A training job checkpoints at each quarter of its work; a failure loses the work since
  its last checkpoint, and the job waits for nodes again and restarts from it.
- A failed node is drained and resumes ``LabScript.repair_time`` later; a scripted
  failure of a node already down does nothing.
- A job waiting to restart is not timed out while it waits: it ends ``TIMEOUT`` as soon
  as it runs again past its limit.
- A promotion takes ``LabScript.promotion_time``: its gates, scripted per stage, take run
  IDs as it starts and their results arrive as it ends (at once if the time is 0).
- A Real job's proxy runs through the ``Runner`` given: it is stepped as its work advances,
  each step's report logged to the ``Tracker`` at the virtual time its work reached that
  step, and saved at each checkpoint and at its end if it completes. Its end, whatever its
  state, carries its data record once it has run a step.
- A Real job whose proxy fails on its own (``RealJobFailed`` from a step or save) fails at
  the time the lab made that call, losing the work since its last checkpoint, a failed
  save saving nothing. It waits for nodes again and restarts from its last checkpoint (an
  eval from its start) up to ``LabScript.real_failure_retries`` times, then ends
  ``FAILED``.

Every run gets its ``RunRecord`` in the lab directory when submitted.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass

from pydantic import Field, ValidationError, field_validator

from orrery.common.contracts.events import (
    EventLog,
    FailureCause,
    JobAccounting,
    JobCheckpointed,
    JobEnded,
    JobFailed,
    JobRestarted,
    JobStarted,
    JobState,
    JobSubmitted,
    LabEvent,
    NodeDrained,
    NodeFailed,
    NodeResumed,
)
from orrery.common.contracts.execution import (
    CheckpointRef,
    DataRecord,
    EvalHandle,
    EvalJob,
    EvalResult,
    JobFailure,
    RealJobFailed,
    Runner,
    ServingHandle,
    StepReport,
    TrainingHandle,
    TrainingJob,
)
from orrery.common.contracts.fake_registry import InMemoryRegistry
from orrery.common.contracts.fake_resolver import FakeResolver
from orrery.common.contracts.hardware import ClusterSpec, Component, Placement
from orrery.common.contracts.lab import (
    ConfirmedJob,
    NodeState,
    NodeStatus,
    Promotion,
    PromotionState,
    QueuedJob,
    SnapshotRef,
)
from orrery.common.contracts.registry import (
    Bound,
    GateResult,
    Lineage,
    ModelName,
    ModelRegistry,
    ModelVersion,
    ModelVersionRef,
    Stage,
)
from orrery.common.contracts.request import Infeasible, JobRequest, ResolvedJob, Resolver
from orrery.common.contracts.resultdir import ResultDir
from orrery.common.contracts.runrecord import RunRecord
from orrery.common.contracts.tracking import TrackedRun, Tracker
from orrery.common.core import (
    Contract,
    Derivation,
    FrozenMap,
    IdMinter,
    JobId,
    LabDir,
    NonBlank,
    Provenance,
    RunId,
    Unit,
    Value,
    VirtualTime,
    convert,
)

EVAL_SECONDS_PER_STEP = 60.0
"""How long the fake lab takes per eval batch, in virtual seconds: illustrative."""
CHECKPOINTS = 4
"""How many times a training job checkpoints, evenly over its work."""
PROJECT = "lab"
"""The tracker project the fake lab logs its runs in."""


class ScriptedFailure(Contract):
    """A node failure the script injects at ``t``: the failing component is ``component``."""

    t: VirtualTime
    node: int = Field(ge=0)
    component: Component = Component.ACCELERATOR


class ScriptedGate(Contract):
    """A release gate whose eval the script answers: the score ``task`` gets, and its bound."""

    suite: NonBlank
    task: NonBlank
    bound: Bound
    threshold: float = Field(allow_inf_nan=False)
    score: float = Field(allow_inf_nan=False)


class LabScript(Contract):
    """What drives the fake lab besides its calls: failures, repair time, retries, gates and
    promotions.

    ``real_failure_retries`` is how many times a job failing on its own is restarted before
    the lab gives up on it; a node failure always restarts it. ``gates`` holds each
    stage's gates by the stage's name; a stage not named has none. ``promotion_time`` is how
    long a promotion takes, in virtual seconds.
    """

    failures: tuple[ScriptedFailure, ...] = ()
    repair_time: float = Field(default=3600.0, gt=0, allow_inf_nan=False)
    real_failure_retries: int = Field(default=0, ge=0)
    promotion_time: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    gates: FrozenMap[tuple[ScriptedGate, ...]] = Field(
        default_factory=FrozenMap, json_schema_extra={"default": {}}
    )

    @field_validator("gates")
    @classmethod
    def _stages(
        cls, gates: FrozenMap[tuple[ScriptedGate, ...]]
    ) -> FrozenMap[tuple[ScriptedGate, ...]]:
        unknown = set(gates) - {stage.value for stage in Stage}
        if unknown:
            raise ValueError(f"no stage is named {sorted(unknown)}")
        return gates


@dataclass
class _Job:
    job_id: JobId
    run_id: RunId
    resolved: ResolvedJob
    submit: VirtualTime
    nodes_wanted: int
    per_node: int
    work: float  # seconds of work, math.inf for serving
    time_limit: float | None
    state: JobState = JobState.PENDING
    start: VirtualTime | None = None
    end: VirtualTime | None = None
    nodes: tuple[int, ...] = ()
    done: float = 0.0  # seconds of work done
    saved: float = 0.0  # work at the last checkpoint
    checkpoint: CheckpointRef | None = None
    next_checkpoint: int = 1  # the next quarter to checkpoint at
    running_since: float = 0.0
    used: float = 0.0  # accelerator-seconds charged
    restarts: int = 0
    failures: int = 0
    own_failures: int = 0  # failures of its proxy on its own
    restarting: bool = False
    training: TrainingHandle | None = None
    evaluating: EvalHandle | None = None
    serving: ServingHandle | None = None
    tracked: TrackedRun | None = None
    logged: int = 0  # the latest step logged
    data: tuple[DataRecord, ...] = ()  # what a training job read, once it ran a step

    def alive(self) -> bool:
        handles = (self.training, self.evaluating, self.serving)
        return any(h is not None and h.alive for h in handles)

    def kill(self) -> None:
        for handle in (self.training, self.evaluating, self.serving):
            if handle is not None and handle.alive:
                handle.kill()
        self.training = self.evaluating = self.serving = None


@dataclass
class _Node:
    job: JobId | None = None
    down_until: float | None = None


def _seconds(value: Value) -> float:
    return convert(value.magnitude, value.unit, Unit.S)


def _gpu_hours(accelerator_seconds: float, formula: str, resolved: ResolvedJob) -> Value:
    """Accelerator time the lab charged the job, naming the estimate its run time came from."""
    source = "fake lab (orrery.common.FakeLab)"
    if resolved.kind == "training":
        estimate = resolved.target_estimate.run.time.derivation
        by = (estimate and estimate.source) or "an estimate that names no source"
        source += f", with run times from {by}"
    return Value(
        magnitude=accelerator_seconds / 3600,
        unit=Unit.GPU_H,
        provenance=Provenance.MODELED,
        derivation=Derivation(formula=f"fake: {formula}", source=source),
    )


class FakeLab:
    """A ``LabAPI`` over ``cluster`` in ``lab``, running on the rules above.

    ``resolver`` completes requests (the fake resolver if none); ``runner`` and ``tracker``
    run and track Real jobs, which are refused without them. It passes ``check_lab_api``.
    """

    def __init__(
        self,
        cluster: ClusterSpec,
        lab: LabDir,
        *,
        resolver: Resolver | None = None,
        runner: Runner | None = None,
        tracker: Tracker | None = None,
        script: LabScript | None = None,
        registry: ModelRegistry | None = None,
    ) -> None:
        self.cluster = cluster
        self.lab = lab
        self._resolver: Resolver = resolver or FakeResolver()
        self._runner = runner
        self._tracker = tracker
        self._script = script or LabScript()
        for failure in self._script.failures:
            if failure.node >= cluster.node_count:
                raise ValueError(f"the script fails node {failure.node}, which the cluster lacks")
        self._pending_failures = sorted(self._script.failures, key=lambda f: (f.t, f.node))
        self._ids = IdMinter()
        self._now = VirtualTime(0)
        self._events: list[LabEvent] = []
        self._jobs: dict[JobId, _Job] = {}
        self._nodes = [_Node() for _ in range(cluster.node_count)]
        self._resolved: list[tuple[ResolvedJob, RunId, bool]] = []
        self._snapshots = 0
        self._promotions: list[Promotion] = []
        self._gating: dict[int, tuple[GateResult, ...]] = {}  # a running promotion's gates
        self.registry: ModelRegistry = registry or InMemoryRegistry()

    # The LabAPI.

    def resolve(self, request: JobRequest) -> ResolvedJob | Infeasible:
        run_id = self._ids.run()
        result = self._resolver.resolve(request, run_id)
        if not isinstance(result, Infeasible):
            self._resolved.append((result, run_id, False))
        return result

    def confirm(
        self,
        resolved: ResolvedJob,
        *,
        accept_defaults: bool = False,
        accept_conflicts: bool = False,
    ) -> ConfirmedJob:
        try:
            return ConfirmedJob(
                resolved=resolved,
                accept_defaults=accept_defaults,
                accept_conflicts=accept_conflicts,
            )
        except ValueError as error:  # a ValidationError is one
            raise ValueError(str(error)) from error

    def submit(self, job: ConfirmedJob) -> JobId:
        resolved = job.resolved
        index = next(
            (i for i, (r, _, used) in enumerate(self._resolved) if not used and r == resolved),
            None,
        )
        if index is None:
            raise ValueError("the lab did not resolve this job, or it is already submitted")
        run_id = self._resolved[index][1]
        nodes, per_node, work, limit = self._shape(resolved)
        if nodes > self.cluster.node_count:
            raise ValueError(
                f"the job asks for {nodes} nodes; the lab has {self.cluster.node_count}"
            )
        if per_node > self.cluster.node.accelerators_per_node:
            raise ValueError(f"the job asks for {per_node} accelerators per node")
        if resolved.proxy is not None and (self._runner is None or self._tracker is None):
            raise ValueError("the lab runs Real jobs only with a runner and a tracker")
        self._resolved[index] = (resolved, run_id, True)
        job_id = self._ids.job()
        record = RunRecord.capture(
            run_id,
            resolved.proxy.seed if resolved.proxy is not None else 0,
            resolved,
            resolved_request=resolved,
        )
        run_dir = self.lab.run(run_id)
        run_dir.path.mkdir(parents=True, exist_ok=True)
        run_dir.record.write_text(record.model_dump_json(), encoding="utf-8", newline="\n")
        self._jobs[job_id] = _Job(
            job_id=job_id,
            run_id=run_id,
            resolved=resolved,
            submit=self._now,
            nodes_wanted=nodes,
            per_node=per_node,
            work=work,
            time_limit=limit,
        )
        self._emit(JobSubmitted, job_id=job_id, run_id=run_id)
        self._schedule()
        return job_id

    def cancel(self, job_id: JobId) -> None:
        job = self._job(job_id)
        if job.state.ended:
            raise ValueError(f"job {job_id} has ended")
        self._end(job, JobState.CANCELLED)
        self._schedule()

    def queue(self) -> tuple[QueuedJob, ...]:
        return tuple(
            QueuedJob(
                job_id=job.job_id,
                run_id=job.run_id,
                kind=job.resolved.kind,
                state=job.state,
                submit=job.submit,
                start=job.start if job.state is JobState.RUNNING else None,
                nodes=job.nodes,
            )
            for job in self._jobs.values()
            if not job.state.ended
        )

    def nodes(self) -> tuple[NodeStatus, ...]:
        def state(node: _Node) -> NodeState:
            if node.down_until is not None:
                return NodeState.DRAINED
            return NodeState.IDLE if node.job is None else NodeState.ALLOCATED

        return tuple(
            NodeStatus(node=n, state=state(node), job_id=node.job)
            for n, node in enumerate(self._nodes)
        )

    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        wanted = sorted(self._jobs) if job_ids is None else sorted({JobId(j) for j in job_ids})
        return tuple(self._accounting(self._job(job_id)) for job_id in wanted)

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        if isinstance(since, bool) or not isinstance(since, int) or since < 0:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"not an event number: {since!r}")
        return tuple(self._events[since:])

    def now(self) -> VirtualTime:
        return self._now

    def run_until(self, t: VirtualTime) -> None:
        if not isinstance(t, VirtualTime):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"not a virtual time: {t!r}")
        if t < self._now:
            raise ValueError(f"{float(t)} s is before the clock's {float(self._now)} s")
        while True:
            when = self._next_happening()
            if when is None or when > t:
                self._advance(float(t))
                return
            self._advance(when)
            self._happen()

    def pause(self) -> None:
        # The fake's clock moves only in run_until: it is always held between calls.
        pass

    def inject_failure(self, node: int) -> None:
        if isinstance(node, bool) or not isinstance(node, int):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"not a node: {node!r}")
        if not 0 <= node < len(self._nodes):
            raise ValueError(f"the cluster has no node {node}")
        if self._nodes[node].down_until is not None:
            raise ValueError(f"node {node} is already down")
        self._fail_node(node, Component.NODE, FailureCause.INJECTED)
        self._schedule()

    def snapshot(self) -> SnapshotRef:
        self._snapshots += 1
        return SnapshotRef(id=self._snapshots, t=self._now)

    def register(
        self,
        name: ModelName,
        run_id: RunId,
        actor: str,
        *,
        checkpoint: CheckpointRef | None = None,
        parent: ModelVersionRef | None = None,
    ) -> ModelVersion:
        job = next((j for j in self._jobs.values() if j.run_id == run_id), None)
        if job is None:
            raise ValueError(f"the lab has no run {run_id}")
        proxy = job.resolved.proxy
        if not isinstance(proxy, TrainingJob):
            raise ValueError(f"{run_id} is not a training run with a proxy")
        ended = next(
            (e for e in self._events if isinstance(e, JobEnded) and e.run_id == run_id), None
        )
        if ended is None:
            raise ValueError(f"{run_id} has not ended")
        saved = {
            e.checkpoint
            for e in self._events
            if isinstance(e, JobCheckpointed | JobEnded) and e.run_id == run_id
        } - {None}
        chosen = ended.checkpoint if checkpoint is None else checkpoint
        if chosen is None or chosen not in saved:
            raise ValueError(f"{run_id} saved no checkpoint {chosen}")
        try:
            lineage = Lineage(
                model=proxy.model,
                data=ended.data,
                record=RunRecord.model_validate_json(
                    self.lab.run(run_id).record.read_text(encoding="utf-8")
                ),
                parent=parent,
            )
        except ValidationError as error:
            raise ValueError(f"not a lineage: {error}") from error
        return self.registry.register(name, chosen, lineage, actor, self._now)

    def promote(
        self,
        ref: ModelVersionRef,
        stage: Stage,
        actor: str,
        reason: str,
        *,
        override: bool = False,
    ) -> Promotion:
        try:
            version = self.registry.get(ref)
        except KeyError as error:
            raise ValueError(f"{ref} is not registered") from error
        if version.stage is stage:
            raise ValueError(f"{ref} is already in {stage}")
        if any(p.ref == ref and p.state is PromotionState.RUNNING for p in self._promotions):
            raise ValueError(f"a promotion of {ref} is running")
        try:
            promotion = Promotion(
                id=len(self._promotions) + 1,
                ref=ref,
                stage=stage,
                actor=actor,
                reason=reason,
                override=override,
                started=self._now,
            )
        except ValueError as error:  # a ValidationError is one
            raise ValueError(str(error)) from error
        self._promotions.append(promotion)
        self._gating[promotion.id] = tuple(
            self._gate(spec, version.checkpoint) for spec in self._script.gates.get(stage.value, ())
        )
        if self._script.promotion_time == 0:
            self._end_promotion(promotion.id)
        return self._promotions[-1]

    def promotion(self, number: int) -> Promotion:
        if isinstance(number, bool) or not isinstance(number, int):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"not a promotion number: {number!r}")
        if not 1 <= number <= len(self._promotions):
            raise ValueError(f"the lab started no promotion {number}")
        return self._promotions[number - 1]

    def _end_promotion(self, number: int) -> None:
        promotion = self._promotions[number - 1]
        gates = self._gating[number]
        ended: dict[str, object] = {"ended": self._now, "gates": gates}
        failed = any(not gate.passed for gate in gates)
        if failed and not promotion.override:
            refusal = (
                f"a gate of {promotion.stage} failed: promoting {promotion.ref} needs an override"
            )
            ended |= {"state": PromotionState.REFUSED, "refusal": refusal}
        else:
            try:
                version = self.registry.set_stage(
                    promotion.ref,
                    promotion.stage,
                    promotion.actor,
                    self._now,
                    promotion.reason,
                    gates,
                    failed,
                )
            except ValueError as error:
                ended |= {"state": PromotionState.REFUSED, "refusal": str(error)}
            else:
                ended |= {"state": PromotionState.PROMOTED, "version": version}
        self._promotions[number - 1] = Promotion.model_validate({**dict(promotion), **ended})
        del self._gating[number]

    def _gate(self, spec: ScriptedGate, checkpoint: CheckpointRef) -> GateResult:
        score = Value(magnitude=spec.score, unit=Unit.ONE, provenance=Provenance.MEASURED)
        result = EvalResult(
            run_id=self._ids.run(),
            checkpoint=checkpoint,
            suite=spec.suite,
            scores=FrozenMap({spec.task: score}),
        )
        return GateResult(result=result, task=spec.task, bound=spec.bound, threshold=spec.threshold)

    # Beyond the LabAPI.

    def write_results(self, result: ResultDir) -> None:
        """Write the lab's events and accounting into ``result``, as a scenario's end would.

        ``result`` should be the lab's own directory, where its runs already are.
        """
        result.write_events(EventLog(events=tuple(self._events)))
        result.write_accounting(self.accounting())

    # The simulation.

    def _job(self, job_id: JobId) -> _Job:
        job = self._jobs.get(job_id)
        if job is None:
            raise ValueError(f"the lab has no job {job_id}")
        return job

    def _shape(self, resolved: ResolvedJob) -> tuple[int, int, float, float | None]:
        """Nodes, accelerators per node, seconds of work and the time limit of a job."""
        if resolved.kind == "training":
            limit = resolved.resources.time_limit
            return (
                resolved.resources.nodes,
                resolved.resources.accelerators_per_node,
                _seconds(resolved.target_estimate.run.time),
                None if limit is None else _seconds(limit),
            )
        if resolved.kind == "eval":
            return 1, 1, resolved.proxy.steps * EVAL_SECONDS_PER_STEP, None
        return 1, 1, math.inf, None

    def _emit(self, kind: type[LabEvent], **fields: object) -> None:
        event = kind.model_validate({"seq": len(self._events), "t": self._now, **fields})
        self._events.append(event)

    def _running(self) -> list[_Job]:
        return [j for j in self._jobs.values() if j.state is JobState.RUNNING]

    def _checkpoint_at(self, job: _Job) -> float | None:
        if job.resolved.kind != "training" or job.next_checkpoint >= CHECKPOINTS:
            return None
        return job.work * job.next_checkpoint / CHECKPOINTS

    def _next_happening(self) -> float | None:
        times: list[float] = []
        for job in self._running():
            times.append(self._now + (job.work - job.done))
            mark = self._checkpoint_at(job)
            if mark is not None:
                times.append(self._now + (mark - job.done))
            if job.time_limit is not None and job.start is not None:
                times.append(job.start + job.time_limit)
        times.extend(n.down_until for n in self._nodes if n.down_until is not None)
        if self._pending_failures:
            times.append(self._pending_failures[0].t)
        times.extend(self._promotion_end(number) for number in self._gating)
        finite = [t for t in times if math.isfinite(t)]
        return max(min(finite), float(self._now)) if finite else None

    def _promotion_end(self, number: int) -> float:
        return self._promotions[number - 1].started + self._script.promotion_time

    def _advance(self, t: float) -> None:
        span = t - self._now
        if span <= 0:
            return
        failed: list[tuple[_Job, JobFailure]] = []
        for job in self._running():
            job.done = min(job.work, job.done + span)
            job.used += span * len(job.nodes) * job.per_node
            try:
                self._step_proxy(job, until=t)
            except RealJobFailed as error:
                failed.append((job, error.reason))
        self._now = VirtualTime(t)
        for job, reason in failed:
            self._fail_job(job, reason)
        if failed:
            self._schedule()

    def _proxy_steps(self, job: _Job) -> int:
        proxy = job.resolved.proxy
        return proxy.steps if isinstance(proxy, TrainingJob | EvalJob) else 0

    def _step_proxy(self, job: _Job, until: float) -> None:
        handle = job.training or job.evaluating
        steps = self._proxy_steps(job)
        if handle is None or steps == 0:
            return
        due = steps if job.done >= job.work else math.floor(steps * job.done / job.work)
        if due <= handle.steps_done:
            return
        self._run_steps(job, handle, due - handle.steps_done, until)

    def _run_steps(
        self, job: _Job, handle: TrainingHandle | EvalHandle, n: int, until: float
    ) -> None:
        """Step ``handle`` ``n`` steps, noting the data a training job read, and log them."""
        reports = handle.step(n)
        if job.training is not None:
            job.data = (job.training.data_record,)
        self._log(job, reports, until)

    def _log(self, job: _Job, reports: tuple[StepReport, ...], until: float) -> None:
        tracked = job.tracked
        if tracked is None:
            return
        steps = self._proxy_steps(job)
        for report in reports:
            if report.step <= job.logged or not report.values:
                continue
            # The time the job's work reached this step, given where it is now.
            behind = job.done - job.work * report.step / steps
            t = VirtualTime(max(until - max(behind, 0.0), float(job.start or 0)))
            tracked.log(dict(report.values), report.step, t)
            job.logged = report.step

    def _happen(self) -> None:
        """Everything due now, in a fixed order: failures, repairs, checkpoints, ends, then
        promotions."""
        now = float(self._now)
        while self._pending_failures and self._pending_failures[0].t <= now:
            failure = self._pending_failures.pop(0)
            if self._nodes[failure.node].down_until is None:
                self._fail_node(failure.node, failure.component, FailureCause.MTBF)
        for n, node in enumerate(self._nodes):
            if node.down_until is not None and node.down_until <= now:
                node.down_until = None
                self._emit(NodeResumed, node=n)
        for job in sorted(self._running(), key=lambda j: j.job_id):
            try:
                mark = self._checkpoint_at(job)
                if mark is not None and self._reached(mark - job.done):
                    self._save(job)
                    job.next_checkpoint += 1
                if self._reached(job.work - job.done):
                    self._end(job, JobState.COMPLETED)
                elif job.time_limit is not None and job.start is not None:
                    if now >= job.start + job.time_limit:
                        self._end(job, JobState.TIMEOUT)
            except RealJobFailed as error:
                self._fail_job(job, error.reason)
        for number in sorted(self._gating):
            if self._promotion_end(number) <= now:
                self._end_promotion(number)
        self._schedule()

    def _reached(self, remaining: float) -> bool:
        """Whether work ``remaining`` seconds away is done now, to the clock's precision."""
        return float(self._now) + remaining <= float(self._now)

    def _save(self, job: _Job) -> None:
        checkpoint = None if job.training is None else job.training.save()
        job.checkpoint = checkpoint
        job.saved = job.done
        self._emit(JobCheckpointed, job_id=job.job_id, run_id=job.run_id, checkpoint=checkpoint)

    def _free(self) -> list[int]:
        return [
            n for n, node in enumerate(self._nodes) if node.job is None and node.down_until is None
        ]

    def _schedule(self) -> None:
        for job in sorted(self._jobs.values(), key=lambda j: j.job_id):
            if job.state is not JobState.PENDING:
                continue
            free = self._free()
            if len(free) < job.nodes_wanted:
                return  # first in, first out: later jobs wait too
            self._start(job, tuple(free[: job.nodes_wanted]))

    def _placement(self, job: _Job) -> Placement:
        return Placement(
            cluster=self.cluster.name, nodes=job.nodes, accelerators_per_node=job.per_node
        )

    def _start(self, job: _Job, nodes: tuple[int, ...]) -> None:
        job.nodes = nodes
        for n in nodes:
            self._nodes[n].job = job.job_id
        job.state = JobState.RUNNING
        if job.restarting:
            job.restarts += 1
            job.restarting = False
            self._emit(
                JobRestarted,
                job_id=job.job_id,
                run_id=job.run_id,
                placement=self._placement(job),
                checkpoint=job.checkpoint,
            )
        else:
            job.start = self._now
            self._emit(
                JobStarted, job_id=job.job_id, run_id=job.run_id, placement=self._placement(job)
            )
        self._launch(job)

    def _launch(self, job: _Job) -> None:
        proxy = job.resolved.proxy
        if proxy is None or self._runner is None or self._tracker is None:
            return
        if isinstance(proxy, TrainingJob):
            if job.checkpoint is None:
                job.training = self._runner.launch(proxy)
            else:
                job.training = self._runner.relaunch(proxy, job.checkpoint)
        elif isinstance(proxy, EvalJob):
            job.evaluating = self._runner.launch(proxy)
        else:
            job.serving = self._runner.launch(proxy)
        if job.tracked is None and job.resolved.kind != "serving":
            record = RunRecord.model_validate_json(
                self.lab.run(job.run_id).record.read_text(encoding="utf-8")
            )
            job.tracked = self._tracker.init(record, PROJECT)

    def _release(self, job: _Job) -> None:
        for n in job.nodes:
            self._nodes[n].job = None
        job.nodes = ()

    def _end(self, job: _Job, state: JobState) -> None:
        eval_result = None
        checkpoint = job.checkpoint
        handle = job.training or job.evaluating
        if state is JobState.COMPLETED and handle is not None:
            # Whatever rounding the clock's path took, a completed job did all its steps.
            missing = self._proxy_steps(job) - handle.steps_done
            if missing > 0:
                self._run_steps(job, handle, missing, float(self._now))
        if state is JobState.COMPLETED and job.training is not None:
            checkpoint = job.training.save()
        if state is JobState.COMPLETED and job.evaluating is not None:
            eval_result = job.evaluating.result()
        job.kill()
        if job.tracked is not None:
            job.tracked.finish()
        job.state = state
        job.end = self._now
        self._release(job)
        self._emit(
            JobEnded,
            job_id=job.job_id,
            run_id=job.run_id,
            state=state,
            checkpoint=checkpoint,
            data=job.data,
            eval_result=eval_result,
        )

    def _fail_node(self, n: int, component: Component, cause: FailureCause) -> None:
        node = self._nodes[n]
        self._emit(NodeFailed, node=n, cause=cause, component=component)
        if node.job is not None:
            self._fail_job(self._jobs[node.job], cause, component, n)
        node.down_until = float(self._now) + self._script.repair_time
        self._emit(NodeDrained, node=n, reason=f"{component} failure")

    def _fail_job(
        self,
        job: _Job,
        cause: FailureCause | JobFailure,
        component: Component | None = None,
        node: int | None = None,
    ) -> None:
        """Fail running ``job``, losing its work since its last checkpoint; then restart it
        later, or, once its own failures pass the script's retries, end it ``FAILED``."""
        lost = (job.done - job.saved) * len(job.nodes) * job.per_node
        self._emit(
            JobFailed,
            job_id=job.job_id,
            run_id=job.run_id,
            cause=cause,
            component=component,
            node=node,
            lost_work=_gpu_hours(
                lost, "accelerators x work since the last checkpoint", job.resolved
            ),
        )
        job.kill()
        job.failures += 1
        job.done = job.saved
        if isinstance(cause, JobFailure):
            job.own_failures += 1
            if job.own_failures > self._script.real_failure_retries:
                self._end(job, JobState.FAILED)
                return
        job.restarting = True
        job.state = JobState.PENDING
        self._release(job)

    def _accounting(self, job: _Job) -> JobAccounting:
        started = job.start is not None
        return JobAccounting(
            job_id=job.job_id,
            run_id=job.run_id,
            state=job.state,
            submit=job.submit,
            start=job.start,
            end=job.end,
            accelerators=job.nodes_wanted * job.per_node if started else 0,
            accelerator_time=_gpu_hours(
                job.used, "allocated accelerators x running time", job.resolved
            ),
            restarts=job.restarts,
            failures=job.failures,
        )
