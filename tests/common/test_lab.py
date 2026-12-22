import io
import platform
import random
from collections.abc import Callable, Iterable
from pathlib import Path

import pytest
from pydantic import ValidationError

from orrery.common import (
    Bound,
    CheckpointRef,
    ClusterSpec,
    Component,
    ConfirmedJob,
    DatasetSource,
    Derivation,
    EventLog,
    FailureCause,
    FakeLab,
    FakeRunner,
    FakeServingHandle,
    FakeTrainingHandle,
    FrozenMap,
    Infeasible,
    InMemoryRegistry,
    InMemoryTrackedRun,
    InMemoryTracker,
    JobAccounting,
    JobCheckpointed,
    JobEnded,
    JobFailed,
    JobFailure,
    JobId,
    JobRequest,
    JobRestarted,
    JobStarted,
    JobState,
    JobSubmitted,
    LabAPI,
    LabDir,
    LabEvent,
    LabScript,
    ModelName,
    ModelVersion,
    ModelVersionRef,
    NodeFailed,
    NodeResumed,
    NodeState,
    NodeStatus,
    Promotion,
    PromotionState,
    Provenance,
    QueuedJob,
    RealJobFailed,
    ResolvedJob,
    ResultDir,
    RunId,
    Runner,
    RunRecord,
    ScriptedFailure,
    ScriptedGate,
    ServingJob,
    SnapshotRef,
    Stage,
    Tracker,
    TrainingJob,
    Unit,
    Value,
    VirtualTime,
    check_lab_api,
    check_round_trip,
    fixtures,
)


def _fake(cluster: ClusterSpec, lab: LabDir) -> FakeLab:
    return FakeLab(cluster, lab, runner=FakeRunner(lab), tracker=InMemoryTracker())


class _FakeLabs:
    """Builds fake labs of ``kind`` for ``check_lab_api``, and fails their runners' jobs."""

    def __init__(self, kind: type[FakeLab] = FakeLab, script: LabScript | None = None) -> None:
        self.kind = kind
        self.script = script
        self.runners: dict[int, FakeRunner] = {}

    def make(self, cluster: ClusterSpec, lab: LabDir) -> LabAPI:
        runner = FakeRunner(lab)
        made = self.kind(cluster, lab, runner=runner, tracker=InMemoryTracker(), script=self.script)
        self.runners[id(made)] = runner
        return made

    def fail(self, lab: LabAPI, run_id: RunId) -> None:
        self.runners[id(lab)].fail(run_id)


def _check(kind: type[FakeLab] = FakeLab, script: LabScript | None = None) -> None:
    labs = _FakeLabs(kind, script)
    check_lab_api(labs.make, labs.fail)


@pytest.mark.parametrize("retries", [0, 1])  # ends a run failing on its own FAILED; restarts it
def test_the_fake_lab_passes_conformance(retries: int) -> None:
    _check(script=LabScript(real_failure_retries=retries))


def test_the_fake_lab_satisfies_the_protocol(tmp_path: Path) -> None:
    lab: LabAPI = _fake(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    assert lab.now() == 0


# Confirmation.


def test_a_job_using_defaults_is_confirmed_only_by_accepting_them() -> None:
    resolved = fixtures.proxied_training_resolution()
    with pytest.raises(ValidationError, match="accept them"):
        ConfirmedJob(resolved=resolved)
    confirmed = ConfirmedJob(resolved=resolved, accept_defaults=True)
    check_round_trip(confirmed)


def test_a_job_with_a_conflict_is_confirmed_only_by_accepting_it() -> None:
    resolved = fixtures.conflicting_budget_training_resolution()
    with pytest.raises(ValidationError, match="accept the conflict"):
        ConfirmedJob(resolved=resolved, accept_defaults=True)
    assert ConfirmedJob(resolved=resolved, accept_defaults=True, accept_conflicts=True)


def test_a_confirmation_read_back_from_json_still_needs_its_acceptance() -> None:
    confirmed = ConfirmedJob(resolved=fixtures.eval_resolution(), accept_defaults=True)
    text = confirmed.model_dump_json().replace('"accept_defaults":true', '"accept_defaults":false')
    with pytest.raises(ValidationError, match="accept them"):
        ConfirmedJob.model_validate_json(text)


def test_the_labs_confirm_refuses_with_a_value_error(tmp_path: Path) -> None:
    lab = _fake(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    with pytest.raises(ValueError, match="accept them"):
        lab.confirm(fixtures.serving_resolution())


# What the queue and nodes show.


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"state": JobState.PENDING, "start": VirtualTime(1)}, "pending job has no start"),
        ({"state": JobState.PENDING, "nodes": (0,)}, "pending job has no start"),
        ({"state": JobState.RUNNING}, "running job has a start"),
        ({"state": JobState.RUNNING, "start": VirtualTime(0)}, "running job has a start and nodes"),
        ({"state": JobState.COMPLETED}, "not in the queue"),
        (
            {"state": JobState.RUNNING, "start": VirtualTime(0), "nodes": (1, 0)},
            "distinct, sorted",
        ),
    ],
)
def test_a_queued_job_is_pending_or_running_consistently(
    fields: dict[str, object], match: str
) -> None:
    base: dict[str, object] = {
        "job_id": JobId(1),
        "run_id": RunId("run-1"),
        "kind": "training",
        "submit": VirtualTime(0),
    }
    with pytest.raises(ValidationError, match=match):
        QueuedJob.model_validate({**base, **fields})


def test_a_node_is_allocated_exactly_when_it_has_a_job() -> None:
    assert NodeStatus(node=0, state=NodeState.ALLOCATED, job_id=JobId(1)).job_id == 1
    with pytest.raises(ValidationError, match="allocated node has a job"):
        NodeStatus(node=0, state=NodeState.ALLOCATED)
    with pytest.raises(ValidationError, match="allocated node has a job"):
        NodeStatus(node=0, state=NodeState.IDLE, job_id=JobId(1))
    assert NodeState("drain") is NodeState.DRAINED


# The fake lab's own rules.


def _confirmed(lab: FakeLab, request: JobRequest) -> ConfirmedJob:
    resolved = lab.resolve(request)
    assert not isinstance(resolved, Infeasible)
    return lab.confirm(resolved, accept_defaults=True)


def _submit(lab: FakeLab, request: JobRequest) -> JobId:
    return lab.submit(_confirmed(lab, request))


class _KeepingTracker(InMemoryTracker):
    """An in-memory tracker that keeps the runs it starts, for a test to read."""

    def __init__(self) -> None:
        super().__init__()
        self.runs: dict[str, InMemoryTrackedRun] = {}

    def init(self, record: RunRecord, project: str) -> InMemoryTrackedRun:
        run = super().init(record, project)
        self.runs[record.run_id] = run
        return run


def _kinds(events: Iterable[LabEvent]) -> list[str]:
    return [e.kind for e in events]


def test_the_fake_lab_runs_jobs_first_in_first_out(tmp_path: Path) -> None:
    lab = _fake(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    big = _submit(lab, fixtures.modeled_training_request())  # all 16 nodes
    small = _submit(lab, fixtures.short_host_training_request())  # 1 node, waits anyway
    assert [(q.job_id, q.state) for q in lab.queue()] == [
        (big, JobState.RUNNING),
        (small, JobState.PENDING),
    ]
    assert {n.state for n in lab.nodes()} == {NodeState.ALLOCATED}
    lab.run_until(VirtualTime(2e8))
    first, second = lab.accounting()
    assert second.start == first.end


def test_a_job_waits_behind_an_earlier_one_even_when_it_would_fit(tmp_path: Path) -> None:
    lab = _fake(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    small = fixtures.host_budget_training_request()  # one node
    jobs = [_submit(lab, r) for r in (small, fixtures.modeled_training_request(), small)]
    # 15 nodes are free, enough for the third job, but the second, asking for 16, is first.
    assert [q.state for q in lab.queue()] == [JobState.RUNNING, JobState.PENDING, JobState.PENDING]
    assert [q.job_id for q in lab.queue()] == jobs


def test_a_modeled_job_runs_for_its_target_estimate(tmp_path: Path) -> None:
    lab = FakeLab(fixtures.multi_rack_cluster(), LabDir(tmp_path))  # no runner needed
    job = _submit(lab, fixtures.modeled_training_request())
    expected = fixtures.modeled_training_resolution().target_estimate.run.time.magnitude
    lab.run_until(VirtualTime(2e8))
    (record,) = lab.accounting([job])
    assert record.state is JobState.COMPLETED
    assert record.elapsed == pytest.approx(expected)
    assert record.accelerator_time.magnitude == pytest.approx(expected * 128 / 3600)
    kinds = _kinds(lab.events())
    assert kinds.count("job_checkpointed") == 3  # each quarter but the end


def test_the_fake_lab_refuses_a_real_job_without_a_runner(tmp_path: Path) -> None:
    lab = FakeLab(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    confirmed = _confirmed(lab, fixtures.proxied_training_request())
    with pytest.raises(ValueError, match="runner and a tracker"):
        lab.submit(confirmed)
    assert lab.events() == ()


def test_a_real_job_trains_its_proxy_and_logs_it_on_the_clock(tmp_path: Path) -> None:
    tracker = _KeepingTracker()
    lab = FakeLab(
        fixtures.multi_rack_cluster(),
        LabDir(tmp_path),
        runner=FakeRunner(LabDir(tmp_path)),
        tracker=tracker,
    )
    job = _submit(lab, fixtures.proxied_training_request())
    lab.run_until(VirtualTime(2e7))
    ended = EventLog(events=lab.events()).ended()[0]
    proxy = fixtures.proxied_training_resolution().proxy
    assert proxy is not None
    assert ended.checkpoint == CheckpointRef(run_id=RunId("run-1"), step=proxy.steps)
    assert ended.data and ended.data[0].source == proxy.dataset
    run = tracker.runs["run-1"]
    curve = run.history("train/loss")
    assert [e.step for e in curve] == list(range(1, proxy.steps + 1))
    times = [float(e.t) for e in curve if e.t is not None]
    assert times == sorted(times) and times[-1] == pytest.approx(float(ended.t))
    # Each step at the time the job's work reached it: a third of the way, a third of the time.
    third = proxy.steps // 3
    assert times[third - 1] == pytest.approx(float(ended.t) * third / proxy.steps)
    assert run.finished
    record = RunRecord.model_validate_json(
        LabDir(tmp_path).run(RunId("run-1")).record.read_text(encoding="utf-8")
    )
    assert record.resolved_request == fixtures.proxied_training_resolution()
    assert job == 1


@pytest.mark.parametrize("seed", [20, 60])  # histories where rounding once lost a step
def test_a_real_job_completes_every_proxy_step_whatever_the_clocks_path(
    tmp_path: Path, seed: int
) -> None:
    rng = random.Random(seed)
    tracker = _KeepingTracker()
    lab = FakeLab(
        fixtures.multi_rack_cluster(),
        LabDir(tmp_path),
        runner=FakeRunner(LabDir(tmp_path)),
        tracker=tracker,
    )
    t = rng.uniform(0, 1000)
    lab.run_until(VirtualTime(t))
    _submit(lab, fixtures.proxied_training_request())
    work = fixtures.proxied_training_resolution().target_estimate.run.time.magnitude
    for _ in range(rng.randint(1, 30)):
        t += rng.uniform(0, work / 5)
        lab.run_until(VirtualTime(t))
        if rng.random() < 0.2:
            queued = lab.queue()
            if queued and queued[0].nodes:
                lab.inject_failure(queued[0].nodes[0])
    lab.run_until(VirtualTime(t + 1e9))
    proxy = fixtures.proxied_training_resolution().proxy
    assert proxy is not None
    (ended,) = EventLog(events=lab.events()).ended()
    assert ended.checkpoint is not None and ended.checkpoint.step == proxy.steps
    assert len(tracker.runs[ended.run_id].history("train/loss")) == proxy.steps


def test_a_scripted_failure_loses_work_since_the_checkpoint_and_restarts(tmp_path: Path) -> None:
    resolution = fixtures.modeled_training_resolution()
    work = resolution.target_estimate.run.time.magnitude
    fail_at = work * 0.3  # after the first quarter's checkpoint
    script = LabScript(failures=(ScriptedFailure(t=VirtualTime(fail_at), node=3),), repair_time=60)
    lab = FakeLab(fixtures.multi_rack_cluster(), LabDir(tmp_path), script=script)
    job = _submit(lab, fixtures.modeled_training_request())
    lab.run_until(VirtualTime(2e8))
    log = EventLog(events=lab.events())
    story = _kinds(log.of_job(job))
    assert story[:4] == ["job_submitted", "job_started", "job_checkpointed", "job_failed"]
    assert "job_restarted" in story
    failed = next(e for e in log.events if e.kind == "job_failed")
    assert isinstance(failed, JobFailed)
    assert failed.lost_work.magnitude == pytest.approx(work * 0.05 * 128 / 3600)
    assert _kinds(e for e in log.events if e.kind.startswith("node")) == [
        "node_failed",
        "node_drained",
        "node_resumed",
    ]
    (record,) = lab.accounting()
    assert (record.failures, record.restarts) == (1, 1)
    # The work since the checkpoint is redone after a 60 s repair.
    assert record.elapsed == pytest.approx(work + work * 0.05 + 60)


def test_a_job_cancelled_while_waiting_to_restart_ends_cancelled(tmp_path: Path) -> None:
    lab = FakeLab(
        fixtures.multi_rack_cluster(), LabDir(tmp_path), script=LabScript(repair_time=1e9)
    )
    job = _submit(lab, fixtures.modeled_training_request())
    lab.run_until(VirtualTime(100))
    lab.inject_failure(0)  # 15 nodes left: the job waits to restart
    (waiting,) = lab.accounting()
    assert (waiting.state, waiting.start, waiting.failures) == (JobState.PENDING, 0, 1)
    lab.cancel(job)
    log = EventLog(events=lab.events())
    assert _kinds(log.of_job(job)) == ["job_submitted", "job_started", "job_failed", "job_ended"]
    (record,) = lab.accounting()
    assert (record.state, record.restarts, record.failures) == (JobState.CANCELLED, 0, 1)
    assert lab.nodes()[0].state is NodeState.DRAINED


def test_accounting_of_something_that_is_not_a_job_id_is_refused(tmp_path: Path) -> None:
    lab = FakeLab(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    with pytest.raises(ValueError, match="not a job ID"):
        lab.accounting(["1"])  # pyright: ignore[reportArgumentType]


def test_a_node_down_shows_drained_until_it_resumes(tmp_path: Path) -> None:
    lab = FakeLab(fixtures.multi_rack_cluster(), LabDir(tmp_path), script=LabScript(repair_time=10))
    lab.inject_failure(2)
    assert lab.nodes()[2].state is NodeState.DRAINED
    lab.run_until(VirtualTime(10))
    assert lab.nodes()[2].state is NodeState.IDLE


def test_a_job_past_its_time_limit_times_out(tmp_path: Path) -> None:
    resolved = fixtures.modeled_training_resolution()
    limited = resolved.model_validate(
        {
            **dict(resolved),
            "resources": resolved.resources.model_validate(
                {
                    **dict(resolved.resources),
                    "time_limit": Value(magnitude=1.0, unit=Unit.H, provenance=Provenance.ASSUMED),
                }
            ),
        }
    )

    class _Resolver:
        def resolve(self, request: JobRequest, run_id: RunId) -> ResolvedJob | Infeasible:
            return limited

    lab = FakeLab(fixtures.multi_rack_cluster(), LabDir(tmp_path), resolver=_Resolver())
    _submit(lab, fixtures.modeled_training_request())
    lab.run_until(VirtualTime(1e8))
    (record,) = lab.accounting()
    assert (record.state, record.elapsed) == (JobState.TIMEOUT, 3600)


def _trained_checkpoint(lab: LabDir) -> None:
    """Run 2's checkpoint at step 10, which the eval and serving fixtures use."""
    job = fixtures.tiny_dense_training_job()
    runner = FakeRunner(lab)
    handle = runner.launch(job.model_validate({**dict(job), "run_id": RunId("run-2")}))
    handle.step(10)
    handle.save()
    handle.kill()


@pytest.mark.parametrize(
    ("derivation", "named"),
    [
        (Derivation(formula="f", source="a calibrated model"), "a calibrated model"),
        (Derivation(formula="f"), "an estimate that names no source"),
        (None, "an estimate that names no source"),
    ],
)
def test_a_training_jobs_accelerator_time_names_the_estimate_it_rests_on(
    tmp_path: Path, derivation: Derivation | None, named: str
) -> None:
    resolved = fixtures.modeled_training_resolution()
    estimate = resolved.target_estimate
    time = estimate.run.time.model_copy(update={"derivation": derivation})
    run = estimate.run.model_copy(update={"time": time})
    estimated = resolved.model_copy(
        update={"target_estimate": estimate.model_copy(update={"run": run})}
    )

    class _Resolver:
        def resolve(self, request: JobRequest, run_id: RunId) -> ResolvedJob | Infeasible:
            return estimated

    script = LabScript(failures=(ScriptedFailure(t=VirtualTime(3600), node=0),))
    lab = FakeLab(
        fixtures.multi_rack_cluster(), LabDir(tmp_path), resolver=_Resolver(), script=script
    )
    _submit(lab, fixtures.modeled_training_request())
    lab.run_until(VirtualTime(1e6))

    (record,) = lab.accounting()
    (failed,) = (e for e in lab.events() if isinstance(e, JobFailed))
    for value in (record.accelerator_time, failed.lost_work):
        assert value.magnitude > 0
        assert value.derivation is not None
        assert value.derivation.source == (
            f"fake lab (orrery.common.FakeLab), with run times from {named}"
        )


def test_an_evals_accelerator_time_rests_on_the_fake_lab_alone(tmp_path: Path) -> None:
    _trained_checkpoint(LabDir(tmp_path))
    lab = _fake(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    _submit(lab, fixtures.eval_request())
    lab.run_until(VirtualTime(4 * 60))
    (record,) = lab.accounting()
    assert record.accelerator_time.derivation is not None
    assert record.accelerator_time.derivation.source == "fake lab (orrery.common.FakeLab)"


def test_an_eval_job_ends_with_its_result(tmp_path: Path) -> None:
    _trained_checkpoint(LabDir(tmp_path))
    lab = _fake(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    job = _submit(lab, fixtures.eval_request())
    lab.run_until(VirtualTime(4 * 60))
    (ended,) = EventLog(events=lab.events()).ended()
    assert ended.job_id == job and ended.state is JobState.COMPLETED
    assert ended.eval_result is not None
    assert ended.eval_result.run_id == ended.run_id
    assert ended.eval_result.checkpoint == CheckpointRef(run_id=RunId("run-2"), step=10)


def test_a_serving_job_runs_until_cancelled(tmp_path: Path) -> None:
    _trained_checkpoint(LabDir(tmp_path))
    lab = _fake(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    job = _submit(lab, fixtures.serving_job_request())
    lab.run_until(VirtualTime(1e9))
    assert [q.state for q in lab.queue()] == [JobState.RUNNING]
    lab.cancel(job)
    (record,) = lab.accounting()
    assert (record.state, record.elapsed) == (JobState.CANCELLED, 1e9)


def test_a_serving_jobs_proxy_is_alive_until_the_job_is_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _trained_checkpoint(LabDir(tmp_path))
    runner = FakeRunner(LabDir(tmp_path))
    launch = runner.launch
    launched: list[FakeServingHandle] = []

    def recorded(job: ServingJob) -> FakeServingHandle:
        handle = launch(job)
        launched.append(handle)
        return handle

    monkeypatch.setattr(runner, "launch", recorded)
    cluster = fixtures.multi_rack_cluster()
    lab = FakeLab(cluster, LabDir(tmp_path), runner=runner, tracker=InMemoryTracker())
    confirmed = _confirmed(lab, fixtures.serving_job_request())
    job = lab.submit(confirmed)
    lab.run_until(VirtualTime(3600))
    (handle,) = launched
    assert handle.job == confirmed.resolved.proxy
    assert handle.alive
    lab.cancel(job)
    assert not handle.alive


def test_a_resolution_never_submitted_leaves_its_run_id_unused(tmp_path: Path) -> None:
    lab = _fake(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    lab.resolve(fixtures.host_budget_training_request())  # run-1, a preview
    _submit(lab, fixtures.host_budget_training_request())  # run-2
    assert [q.run_id for q in lab.queue()] == ["run-2"]


def test_the_fake_lab_writes_a_result_directory_that_reads_back(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    lab = FakeLab(
        fixtures.multi_rack_cluster(),
        result,
        script=LabScript(failures=(ScriptedFailure(t=VirtualTime(1e6), node=0),)),
    )
    _submit(lab, fixtures.modeled_training_request())
    lab.run_until(VirtualTime(2e8))
    lab.write_results(result)
    assert result.read_events() == EventLog(events=lab.events())
    assert result.read_accounting() == lab.accounting()
    assert result.run(RunId("run-1")).record.exists()


def test_the_same_lab_history_gives_the_same_events(tmp_path: Path) -> None:
    def run(folder: str) -> tuple[LabEvent, ...]:
        lab = _fake(fixtures.multi_rack_cluster(), LabDir(tmp_path / folder))
        _submit(lab, fixtures.short_training_request())
        _submit(lab, fixtures.modeled_training_request())
        lab.inject_failure(5)
        lab.run_until(VirtualTime(3e8))
        return lab.events()

    assert run("a") == run("b")


def test_a_script_failing_a_node_the_cluster_lacks_is_refused(tmp_path: Path) -> None:
    script = LabScript(failures=(ScriptedFailure(t=VirtualTime(0), node=16),))
    with pytest.raises(ValueError, match="cluster lacks"):
        FakeLab(fixtures.multi_rack_cluster(), LabDir(tmp_path), script=script)


# Labs that break one rule, to show conformance catches it.


class _ConfirmsAnything(FakeLab):
    def confirm(
        self,
        resolved: ResolvedJob,
        *,
        accept_defaults: bool = False,
        accept_conflicts: bool = False,
    ) -> ConfirmedJob:
        return ConfirmedJob.model_construct(resolved=resolved)


class _TakesResubmissions(FakeLab):
    def submit(self, job: ConfirmedJob) -> JobId:
        job_id = super().submit(job)
        self._resolved.append((job.resolved, RunId(f"run-{50 + job_id}"), False))
        return job_id


class _GivesEveryEvent(FakeLab):
    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        return super().events(0 if since > 0 else since)


class _ForgetsRestarts(FakeLab):
    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        return tuple(
            r.model_validate({**dict(r), "failures": r.failures + 1})
            for r in super().accounting(job_ids)
        )


class _ChargesNothing(FakeLab):
    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        return tuple(
            r.model_validate(
                {
                    **dict(r),
                    "accelerator_time": r.accelerator_time.model_copy(update={"magnitude": 0.0}),
                }
            )
            for r in super().accounting(job_ids)
        )


class _KeepsCancelledNodes(FakeLab):
    """Still shows a cancelled running job on its nodes."""

    held: dict[int, JobId]

    def cancel(self, job_id: JobId) -> None:
        held = getattr(self, "held", {})
        for queued in self.queue():
            if queued.job_id == job_id:
                held |= dict.fromkeys(queued.nodes, job_id)
        self.held = held
        super().cancel(job_id)

    def nodes(self) -> tuple[NodeStatus, ...]:
        held = getattr(self, "held", {})
        return tuple(
            NodeStatus(node=n.node, state=NodeState.ALLOCATED, job_id=held[n.node])
            if n.node in held and n.state is NodeState.IDLE
            else n
            for n in super().nodes()
        )


class _IgnoresThePast(FakeLab):
    def run_until(self, t: VirtualTime) -> None:
        if t >= self.now():
            super().run_until(t)


def _own(event: LabEvent) -> bool:
    return isinstance(event, JobFailed) and isinstance(event.cause, JobFailure)


def _failed_end(event: LabEvent) -> bool:
    return isinstance(event, JobEnded) and event.state is JobState.FAILED


def _rewrite(
    events: tuple[LabEvent, ...], which: Callable[[LabEvent], bool], **update: object
) -> tuple[LabEvent, ...]:
    return tuple(e.model_validate({**dict(e), **update}) if which(e) else e for e in events)


class _LetsOwnFailuresOut(FakeLab):
    """Raises a job's own failure out of ``run_until`` instead of recording it."""

    def run_until(self, t: VirtualTime) -> None:
        before = len(self.events())
        super().run_until(t)
        for event in self.events(before):
            if isinstance(event, JobFailed) and isinstance(event.cause, JobFailure):
                raise RealJobFailed(event.cause, "let out")


class _BlamesTheFleet(FakeLab):
    """Records a job's own failure as a node's accelerator failing."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        return _rewrite(
            super().events(since),
            _own,
            cause=FailureCause.MTBF,
            component=Component.ACCELERATOR,
            node=0,
        )


class _LosesNothing(FakeLab):
    """Records a job's own failure as losing no work."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        return tuple(
            e.model_validate(
                {**dict(e), "lost_work": e.lost_work.model_copy(update={"magnitude": 0.0})}
            )
            if isinstance(e, JobFailed) and isinstance(e.cause, JobFailure)
            else e
            for e in super().events(since)
        )


class _LosesALittle(FakeLab):
    """Records a job's own failure as losing half an accelerator-hour: a lab that keeps the
    contract, which asks only for some lost work."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        lost = Value(
            magnitude=0.5,
            unit=Unit.GPU_H,
            provenance=Provenance.MODELED,
            derivation=Derivation(formula="half an hour", source="a test"),
        )
        return _rewrite(super().events(since), _own, lost_work=lost)


class _NeverEndsFailedRuns(FakeLab):
    """Records nothing about a job it gives up on after its own failure."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        super().events(since)  # its refusals
        return _shown([e for e in super().events() if not _failed_end(e)], since)


class _EndsFailedRunsCancelled(FakeLab):
    """Ends a job it gives up on after its own failure ``CANCELLED``."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        return _rewrite(super().events(since), _failed_end, state=JobState.CANCELLED)


class _DropsAFailedRunsData(FakeLab):
    """Ends a job it gives up on after its own failure without the data it read."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        return _rewrite(super().events(since), _failed_end, data=())


class _ListsFailedRuns(FakeLab):
    """Lists a job it ended ``FAILED`` as pending until the clock moves."""

    def queue(self) -> tuple[QueuedJob, ...]:
        ended = [e for e in self.events() if _failed_end(e) and e.t == self.now()]
        return super().queue() + tuple(
            QueuedJob(
                job_id=e.job_id,
                run_id=e.run_id,
                kind="training",
                state=JobState.PENDING,
                submit=VirtualTime(0),
            )
            for e in ended
            if isinstance(e, JobEnded)
        )


class _KeepsFailedNodes(FakeLab):
    """Still shows a job it ended ``FAILED`` on the nodes it started on."""

    def nodes(self) -> tuple[NodeStatus, ...]:
        failed = {e.job_id for e in self.events() if isinstance(e, JobEnded) and _failed_end(e)}
        held = {
            n: e.job_id
            for e in self.events()
            if isinstance(e, JobStarted) and e.job_id in failed
            for n in e.placement.nodes
        }
        return tuple(
            NodeStatus(node=n.node, state=NodeState.ALLOCATED, job_id=held[n.node])
            if n.node in held and n.state is NodeState.IDLE
            else n
            for n in super().nodes()
        )


class _UncountsFailedRuns(FakeLab):
    """Counts no failure for a job it ended ``FAILED``."""

    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        return tuple(
            r.model_validate({**dict(r), "failures": 0}) if r.state is JobState.FAILED else r
            for r in super().accounting(job_ids)
        )


class _RefusesFailedRuns(FakeLab):
    """Refuses to register a run that ended ``FAILED``."""

    def register(
        self,
        name: ModelName,
        run_id: RunId,
        actor: str,
        *,
        checkpoint: CheckpointRef | None = None,
        parent: ModelVersionRef | None = None,
    ) -> ModelVersion:
        ended = [e for e in self.events() if isinstance(e, JobEnded) and e.run_id == run_id]
        if ended and ended[0].state is JobState.FAILED:
            raise ValueError(f"{run_id} failed")
        return super().register(name, run_id, actor, checkpoint=checkpoint, parent=parent)


class _RegistersAFailedRunWithoutData(FakeLab):
    """Registers a run that ended ``FAILED`` with a lineage that read no data."""

    def register(
        self,
        name: ModelName,
        run_id: RunId,
        actor: str,
        *,
        checkpoint: CheckpointRef | None = None,
        parent: ModelVersionRef | None = None,
    ) -> ModelVersion:
        version = super().register(name, run_id, actor, checkpoint=checkpoint, parent=parent)
        ended = [e for e in self.events() if isinstance(e, JobEnded) and e.run_id == run_id]
        if ended and ended[0].state is JobState.FAILED:
            lineage = version.lineage.model_copy(update={"data": ()})
            return version.model_copy(update={"lineage": lineage})
        return version


class _ForgetsCheckpointsOnFailing(FakeLab):
    """Drops a job's checkpoints from its events once it fails on its own."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        super().events(since)  # its refusals
        events = super().events()
        failed = {e.job_id for e in events if isinstance(e, JobFailed) and _own(e)}
        shown = [e for e in events if not (isinstance(e, JobCheckpointed) and e.job_id in failed)]
        return _shown(shown, since)


class _RestartsFromScratch(FakeLab):
    """Restarts every failed job from no checkpoint."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        return _rewrite(
            super().events(since), lambda e: isinstance(e, JobRestarted), checkpoint=None
        )


class _TimesOutRestartedRuns(FakeLab):
    """Ends a job restarted after its own failure ``TIMEOUT`` instead of completing it."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        super().events(since)  # its refusals
        events = super().events()
        failed = {e.job_id for e in events if isinstance(e, JobFailed) and _own(e)}
        return _rewrite(
            events,
            lambda e: isinstance(e, JobEnded) and e.job_id in failed,
            state=JobState.TIMEOUT,
        )[since:]


class _RestartsAfterASecond(FakeLab):
    """Holds a job that failed on its own a second before restarting it: a lab that keeps
    the contract, whose restart is not at the instant of the failure."""

    def _schedule(self) -> None:
        last: dict[JobId, LabEvent] = {}
        for event in self.events():
            if isinstance(event, JobFailed | JobEnded | JobRestarted):
                last[event.job_id] = event
        if any(_own(e) and float(self.now()) < float(e.t) + 1 for e in last.values()):
            return
        super()._schedule()

    def run_until(self, t: VirtualTime) -> None:
        super().run_until(t)
        self._schedule()


class _EndsFailedJobs(FakeLab):
    """Ends a job whose node failed instead of restarting it."""

    def inject_failure(self, node: int) -> None:
        running = [q.job_id for q in self.queue() if node in q.nodes]
        super().inject_failure(node)
        for job_id in running:
            self.cancel(job_id)


class _EndsFailedJobsThatSavedNothing(FakeLab):
    """Ends a job whose node failed after it ran steps but before it saved any."""

    def inject_failure(self, node: int) -> None:
        lost = [j.job_id for j in self._running() if node in j.nodes and j.data and j.saved == 0]
        super().inject_failure(node)
        for job_id in lost:
            self.cancel(job_id)


class _LogsLostStepsAgain(FakeLab):
    """Logs the steps a restarted job runs again, which its tracker already has."""

    def inject_failure(self, node: int) -> None:
        for job in self._running():
            job.logged = 0
        super().inject_failure(node)


# Labs that break one part of a guard, and nothing else the check looks at: each case fails
# with DID NOT RAISE if that part of its guard is deleted.


class _StartsTheClockLate(FakeLab):
    """A new lab whose clock already reads 1 s, everything after it consistent."""

    def __init__(
        self,
        cluster: ClusterSpec,
        lab: LabDir,
        *,
        runner: Runner | None = None,
        tracker: Tracker | None = None,
        script: LabScript | None = None,
    ) -> None:
        super().__init__(cluster, lab, runner=runner, tracker=tracker, script=script)
        self.run_until(VirtualTime(1))


class _ListsAnEventBeforeAnyJob(FakeLab):
    """Lists a submission before any job is submitted."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        events = super().events(since)
        if super().accounting():
            return events
        return (JobSubmitted(seq=0, t=VirtualTime(0), job_id=JobId(1), run_id=RunId("run-1")),)[
            since:
        ]


class _QueuesAJobBeforeAnyIsSubmitted(FakeLab):
    """Lists a pending job before any job is submitted."""

    def queue(self) -> tuple[QueuedJob, ...]:
        if super().accounting():
            return super().queue()
        return (
            QueuedJob(
                job_id=JobId(1),
                run_id=RunId("run-1"),
                kind="training",
                state=JobState.PENDING,
                submit=VirtualTime(0),
            ),
        )


class _AccountsAJobBeforeAnyIsSubmitted(FakeLab):
    """Lists accounting for a pending job before any job is submitted."""

    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        records = super().accounting(job_ids)
        if records or job_ids is not None:
            return records
        return (
            JobAccounting(
                job_id=JobId(1),
                run_id=RunId("run-1"),
                state=JobState.PENDING,
                submit=VirtualTime(0),
                accelerator_time=Value(
                    magnitude=0.0,
                    unit=Unit.GPU_H,
                    provenance=Provenance.MODELED,
                    derivation=Derivation(formula="none ran", source="a test"),
                ),
            ),
        )


class _RecordsAnInjectedFailureLate(FakeLab):
    """Holds back the ``late`` events an injected failure records until the clock moves."""

    late: type[LabEvent]
    held: frozenset[int] = frozenset()

    def inject_failure(self, node: int) -> None:
        before = len(super().events())
        super().inject_failure(node)
        events = super().events()
        self.held = frozenset(
            i for i in range(before, len(events)) if isinstance(events[i], self.late)
        )

    def run_until(self, t: VirtualTime) -> None:
        super().run_until(t)
        self.held = frozenset()

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        super().events(since)  # its refusals
        shown = [e for i, e in enumerate(super().events()) if i not in self.held]
        return _shown(shown, since)


class _FailsANodeLate(_RecordsAnInjectedFailureLate):
    """Records an injected node failure only once the clock moves; its job's at once."""

    late = NodeFailed


class _FailsANodesJobLate(_RecordsAnInjectedFailureLate):
    """Records the failure of an injected node's job only once the clock moves."""

    late = JobFailed


class _SnapshotsAtZero(FakeLab):
    """Numbers snapshots from 1, but gives each the time 0."""

    def snapshot(self) -> SnapshotRef:
        return super().snapshot().model_copy(update={"t": VirtualTime(0)})


class _NumbersEverySnapshot1(FakeLab):
    """Gives every snapshot the number 1, at the clock's time."""

    def snapshot(self) -> SnapshotRef:
        return super().snapshot().model_copy(update={"id": 1})


def _shown(events: Iterable[LabEvent], since: int) -> tuple[LabEvent, ...]:
    """``events`` numbered from 0 again, from ``since`` on."""
    return tuple(e.model_copy(update={"seq": i}) for i, e in enumerate(events))[since:]


_UNTOUCHED = JobId(3)
"""A job the check submits third and never cancels or fails, so it runs to completion."""


class _LosesAJob(FakeLab):
    """Never ends job 3, nor lists it: its events and accounting have it still running."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        super().events(since)  # its refusals
        shown = [
            e for e in super().events() if not (isinstance(e, JobEnded) and e.job_id == _UNTOUCHED)
        ]
        return _shown(shown, since)

    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        return tuple(
            r.model_validate({**dict(r), "state": JobState.RUNNING, "end": None})
            if r.job_id == _UNTOUCHED and r.state.ended
            else r
            for r in super().accounting(job_ids)
        )


def _cancelled_running(events: Iterable[LabEvent]) -> dict[JobId, tuple[int, ...]]:
    """Each job cancelled once it started, with the nodes it started on."""
    events = tuple(events)
    cancelled = {
        e.job_id for e in events if isinstance(e, JobEnded) and e.state is JobState.CANCELLED
    }
    return {
        e.job_id: e.placement.nodes
        for e in events
        if isinstance(e, JobStarted) and e.job_id in cancelled
    }


class _ListsCancelledRunningJobs(FakeLab):
    """Still lists a job cancelled once it started as pending, its nodes freed."""

    def queue(self) -> tuple[QueuedJob, ...]:
        return super().queue() + tuple(
            QueuedJob(
                job_id=r.job_id,
                run_id=r.run_id,
                kind="training",
                state=JobState.PENDING,
                submit=r.submit,
            )
            for r in super().accounting(_cancelled_running(self.events()))
        )


class _ShowsACancelledJobElsewhere(FakeLab):
    """Shows a job cancelled once it started on an idle node it did not run on."""

    def nodes(self) -> tuple[NodeStatus, ...]:
        nodes = list(super().nodes())
        for job_id, held in _cancelled_running(self.events()).items():
            free = [n.node for n in nodes if n.state is NodeState.IDLE and n.node not in held]
            if free:
                nodes[free[0]] = NodeStatus(node=free[0], state=NodeState.ALLOCATED, job_id=job_id)
        return tuple(nodes)


class _GivesCancelledNodesToAGhost(FakeLab):
    """Shows the nodes of a job cancelled once it started allocated to a job it never had."""

    def nodes(self) -> tuple[NodeStatus, ...]:
        held = {n for nodes in _cancelled_running(self.events()).values() for n in nodes}
        return tuple(
            NodeStatus(node=n.node, state=NodeState.ALLOCATED, job_id=JobId(99))
            if n.node in held and n.state is NodeState.IDLE
            else n
            for n in super().nodes()
        )


class _AccountsAPhantomJob(FakeLab):
    """Lists, in all its accounting, a job one past its last, with no events."""

    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        records = super().accounting(job_ids)
        if job_ids is not None or not records:
            return records
        last = records[-1]
        return (*records, last.model_validate({**dict(last), "job_id": JobId(last.job_id + 1)}))


class _IgnoresAPendingCancel(FakeLab):
    """Leaves a job cancelled before it started to run, refusing only a second cancel."""

    ignored: frozenset[JobId] = frozenset()

    def cancel(self, job_id: JobId) -> None:
        if job_id in self.ignored:
            raise ValueError(f"job {job_id} has ended")
        if any(q.job_id == job_id and q.state is JobState.PENDING for q in self.queue()):
            self.ignored = self.ignored | {job_id}
            return
        super().cancel(job_id)


class _ForgetsACancelledEnd(FakeLab):
    """Forgets the first cancelled running job's end once a later job is submitted."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        super().events(since)  # its refusals
        events = super().events()
        cancelled = min(_cancelled_running(events), default=None)
        # With none cancelled, nothing is dropped whatever ``later`` is.
        later = any(isinstance(e, JobSubmitted) and e.job_id > (cancelled or 0) for e in events)
        shown = [
            e for e in events if not (later and isinstance(e, JobEnded) and e.job_id == cancelled)
        ]
        return _shown(shown, since)


_LAST = JobId(4)
"""The job of the check's first four that ends last, never cancelled or failed."""
_PENDING = JobId(2)
"""The job the check cancels while it waits for nodes, at time 0."""
_LATE = JobId(5)
"""The job the check submits once the first four ended, and cancels as it starts."""


class _CancelsAnUntouchedJob(FakeLab):
    """Ends job 4, which nobody cancels or fails, ``CANCELLED``, its accounting agreeing."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        return _rewrite(
            super().events(since),
            lambda e: isinstance(e, JobEnded) and e.job_id == _LAST,
            state=JobState.CANCELLED,
        )

    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        return tuple(
            r.model_validate({**dict(r), "state": JobState.CANCELLED})
            if r.job_id == _LAST and r.state.ended
            else r
            for r in super().accounting(job_ids)
        )


class _EndsAnotherJobCancelledLast(FakeLab):
    """Once the late job has ended, shows it still running, and the pending job cancelled
    at the late job's end in its place, its accounting agreeing."""

    def _late_end(self) -> JobEnded | None:
        return next(
            (e for e in super().events() if isinstance(e, JobEnded) and e.job_id == _LATE), None
        )

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        super().events(since)  # its refusals
        late = self._late_end()
        events = super().events()
        if late is None:
            return events[since:]
        (pending,) = (e for e in events if isinstance(e, JobEnded) and e.job_id == _PENDING)
        moved = pending.model_copy(update={"t": late.t})
        shown = [moved if e == late else e for e in events if e != pending]
        return _shown(shown, since)

    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        late = self._late_end()
        if late is None:
            return super().accounting(job_ids)
        return tuple(
            r.model_validate({**dict(r), "end": late.t})
            if r.job_id == _PENDING
            else r.model_validate({**dict(r), "state": JobState.RUNNING, "end": None})
            if r.job_id == _LATE
            else r
            for r in super().accounting(job_ids)
        )


class _NumbersEventsFrom1(FakeLab):
    """Numbers its events from 1, so they do not make an ``EventLog``."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        return tuple(e.model_copy(update={"seq": e.seq + 1}) for e in super().events(since))


class _HidesACompletedEnd(FakeLab):
    """Once the late job is submitted, shows job 1, completed, still running."""

    def _late(self) -> bool:
        return any(isinstance(e, JobSubmitted) and e.job_id == _LATE for e in super().events())

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        super().events(since)  # its refusals
        late = self._late()
        shown = [
            e
            for e in super().events()
            if not (late and isinstance(e, JobEnded) and e.job_id == JobId(1))
        ]
        return _shown(shown, since)

    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        late = self._late()
        return tuple(
            r.model_validate({**dict(r), "state": JobState.RUNNING, "end": None})
            if late and r.job_id == JobId(1)
            else r
            for r in super().accounting(job_ids)
        )


class _AccountsEverySubmissionAtZero(FakeLab):
    """Accounts every job as submitted at time 0."""

    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        return tuple(
            r.model_validate({**dict(r), "submit": VirtualTime(0)})
            for r in super().accounting(job_ids)
        )


class _AccountsAJobUnderAnotherRun(FakeLab):
    """Accounts job 3 under a run it does not have."""

    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        return tuple(
            r.model_validate({**dict(r), "run_id": RunId("run-99")})
            if r.job_id == _UNTOUCHED
            else r
            for r in super().accounting(job_ids)
        )


@pytest.mark.parametrize(
    ("kind", "match"),
    [
        (_ConfirmsAnything, "takes a job using defaults"),
        (_TakesResubmissions, "takes a job already submitted"),
        (_GivesEveryEvent, "events from a number on"),
        (_ForgetsRestarts, "miscounts its failures"),
        (_IgnoresThePast, "takes a past time"),
        (_ChargesNothing, "charges it no accelerator time"),
        (_KeepsCancelledNodes, "free a cancelled running job's nodes"),
        (_EndsFailedJobs, "does not restart a job whose node failed"),
        (_EndsFailedJobsThatSavedNothing, "does not restart a job whose node failed"),
        (_LetsOwnFailuresOut, "lets a job's own failure out"),
        (_BlamesTheFleet, "own failure as its reason"),
        (_LosesNothing, "loses no work"),
        (_EndsFailedRunsCancelled, "neither restarts a job failing on its own nor ends it FAILED"),
        (_NeverEndsFailedRuns, "neither restarts a job failing on its own nor ends it FAILED"),
        (_DropsAFailedRunsData, "failed run without its last checkpoint and data"),
        (_ListsFailedRuns, "keeps a job it ended FAILED in its queue"),
        (_KeepsFailedNodes, "keeps a job it ended FAILED in its queue or nodes"),
        (_UncountsFailedRuns, "miscounts its failures"),
        (_RefusesFailedRuns, "refuses to register a failed run"),
        (_RegistersAFailedRunWithoutData, "does not register a failed run at its checkpoint"),
        (_ForgetsCheckpointsOnFailing, "records no checkpoint before a job fails past"),
        (_StartsTheClockLate, "a new lab has a history"),
        (_ListsAnEventBeforeAnyJob, "a new lab has a history"),
        (_QueuesAJobBeforeAnyIsSubmitted, "a new lab has a history"),
        (_AccountsAJobBeforeAnyIsSubmitted, "a new lab has a history"),
        (_FailsANodeLate, "does not fail a running job's node and its job"),
        (_FailsANodesJobLate, "does not fail a running job's node and its job"),
        (_SnapshotsAtZero, "number its snapshots from 1 at the clock's time"),
        (_NumbersEverySnapshot1, "number its snapshots from 1 at the clock's time"),
        (_LosesAJob, "does not end every job once"),
        (_IgnoresAPendingCancel, "a cancelled one cancelled"),
        (_ForgetsACancelledEnd, "accounting ends a job that has not"),
        (_CancelsAnUntouchedJob, "does not complete a job nobody cancelled or failed"),
        (_EndsAnotherJobCancelledLast, "does not end a cancelled running job cancelled"),
        (_NumbersEventsFrom1, "events do not make an EventLog"),
        (_ListsCancelledRunningJobs, "free a cancelled running job's nodes"),
        (_ShowsACancelledJobElsewhere, "free a cancelled running job's nodes"),
        (_GivesCancelledNodesToAGhost, "free a cancelled running job's nodes"),
        (_AccountsAPhantomJob, "accounting does not match its submission"),
        (_AccountsEverySubmissionAtZero, "accounting does not match its submission"),
        (_AccountsAJobUnderAnotherRun, "accounting does not match its submission"),
    ],
)
def test_conformance_catches_a_lab_that_breaks_the_contract(
    kind: type[FakeLab], match: str
) -> None:
    with pytest.raises(AssertionError, match=match):
        _check(kind)


def test_conformance_runs_steps_again_after_a_node_failure() -> None:
    with pytest.raises(ValueError, match="step 1 is before the run's latest, 2"):  # the tracker's
        _check(_LogsLostStepsAgain)


@pytest.mark.parametrize(
    ("kind", "match"),
    [
        (_RestartsFromScratch, "from its last checkpoint"),
        (_TimesOutRestartedRuns, "does not complete a job restarted after failing"),
    ],
)
def test_conformance_catches_a_lab_that_restarts_a_failed_run_wrongly(
    kind: type[FakeLab], match: str
) -> None:
    with pytest.raises(AssertionError, match=match):
        _check(kind, LabScript(real_failure_retries=1))


def test_conformance_takes_a_lab_whose_own_failure_loses_a_little_work() -> None:
    _check(_LosesALittle)


def test_conformance_takes_a_lab_whose_restart_after_a_failure_waits() -> None:
    _check(_RestartsAfterASecond, LabScript(real_failure_retries=1))


def test_an_ended_event_is_what_the_lab_reports(tmp_path: Path) -> None:
    lab = FakeLab(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    job = _submit(lab, fixtures.modeled_training_request())
    lab.cancel(job)
    (ended,) = (e for e in lab.events() if isinstance(e, JobEnded))
    assert ended.state is JobState.CANCELLED


# Registering a run and promoting its version.


def _trained(lab: FakeLab) -> RunId:
    """Run the short training fixture to its end, and give its run."""
    _submit(lab, fixtures.short_training_request())
    lab.run_until(VirtualTime(2e7))
    (ended,) = EventLog(events=lab.events()).ended()
    return ended.run_id


def _gated(
    tmp_path: Path, *gates: ScriptedGate, registry: InMemoryRegistry | None = None
) -> FakeLab:
    script = LabScript(gates=FrozenMap({"staging": gates}))
    return FakeLab(
        fixtures.multi_rack_cluster(),
        LabDir(tmp_path),
        runner=FakeRunner(LabDir(tmp_path)),
        tracker=InMemoryTracker(),
        script=script,
        registry=registry,
    )


def _loss_gate(score: float) -> ScriptedGate:
    return ScriptedGate(
        suite="heldout", task="loss", bound=Bound.AT_MOST, threshold=3.5, score=score
    )


def _moved(promotion: Promotion) -> ModelVersion:
    """The version a promotion moved; it must have ended promoted."""
    assert promotion.state is PromotionState.PROMOTED, promotion.refusal
    assert promotion.version is not None
    return promotion.version


def test_a_passing_gate_lets_a_version_into_its_stage(tmp_path: Path) -> None:
    lab = _gated(tmp_path, _loss_gate(3.4))
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    staged = _moved(lab.promote(version.ref, Stage.STAGING, "dev", "ready"))
    change = staged.history[-1]
    (gate,) = change.gates
    assert gate.passed and gate.score == 3.4 and not change.overridden
    assert gate.result.checkpoint == version.checkpoint
    assert gate.result.run_id not in {r.run_id for r in lab.accounting()}
    assert lab.registry.get(version.ref).stage is Stage.STAGING


def test_a_failing_gate_ends_a_promotion_refused_unless_overridden(tmp_path: Path) -> None:
    lab = _gated(tmp_path, _loss_gate(3.4), _loss_gate(3.6))
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    refused = lab.promote(version.ref, Stage.STAGING, "dev", "ready")
    assert (refused.state, refused.version) == (PromotionState.REFUSED, None)
    assert refused.refusal is not None and "needs an override" in refused.refusal
    assert [g.passed for g in refused.gates] == [True, False]  # the evals ran
    assert lab.registry.get(version.ref).stage is Stage.CANDIDATE
    staged = _moved(lab.promote(version.ref, Stage.STAGING, "lead", "known flake", override=True))
    change = staged.history[-1]
    assert change.overridden and [g.passed for g in change.gates] == [True, False]
    gate_runs = {g.result.run_id for g in change.gates + refused.gates}
    assert len(gate_runs) == 4  # every gate run took a new run ID
    assert (change.actor, change.reason) == ("lead", "known flake")


def test_an_override_with_every_gate_passed_overrides_nothing(tmp_path: Path) -> None:
    lab = _gated(tmp_path, _loss_gate(3.4))
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    staged = _moved(lab.promote(version.ref, Stage.STAGING, "dev", "ready", override=True))
    assert not staged.history[-1].overridden


def test_a_stage_with_no_gates_takes_a_version_without_any(tmp_path: Path) -> None:
    lab = _gated(tmp_path, _loss_gate(3.6))
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    archived = _moved(lab.promote(version.ref, Stage.ARCHIVED, "dev", "superseded"))
    assert archived.history[-1].gates == ()


# Asynchronous promotion.


def _timed(tmp_path: Path, *gates: ScriptedGate, promotion_time: float = 600.0) -> FakeLab:
    script = LabScript(gates=FrozenMap({"staging": gates}), promotion_time=promotion_time)
    return FakeLab(
        fixtures.multi_rack_cluster(),
        LabDir(tmp_path),
        runner=FakeRunner(LabDir(tmp_path)),
        tracker=InMemoryTracker(),
        script=script,
    )


def test_a_promotion_runs_for_its_time_then_moves_the_version_at_its_end(
    tmp_path: Path,
) -> None:
    lab = _timed(tmp_path, _loss_gate(3.4))
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    start = lab.now()
    running = lab.promote(version.ref, Stage.STAGING, "dev", "ready")
    assert (running.id, running.state, running.started) == (1, PromotionState.RUNNING, start)
    assert (running.ended, running.version, running.gates) == (None, None, ())
    lab.run_until(VirtualTime(start + 599))
    assert lab.promotion(1).state is PromotionState.RUNNING
    assert lab.registry.get(version.ref).stage is Stage.CANDIDATE
    lab.run_until(VirtualTime(start + 1000))
    ended = lab.promotion(1)
    staged = _moved(ended)
    assert ended.ended == start + 600
    assert staged.history[-1].t == start + 600 and len(ended.gates) == 1
    assert lab.registry.get(version.ref) == staged


def test_a_promotion_with_a_failed_gate_ends_refused_at_its_end(tmp_path: Path) -> None:
    lab = _timed(tmp_path, _loss_gate(3.6))
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    start = lab.now()
    lab.promote(version.ref, Stage.STAGING, "dev", "ready")
    lab.run_until(VirtualTime(start + 600))
    ended = lab.promotion(1)
    assert (ended.state, ended.ended) == (PromotionState.REFUSED, start + 600)
    assert [g.passed for g in ended.gates] == [False]
    assert lab.registry.get(version.ref).stage is Stage.CANDIDATE


def test_a_version_with_a_promotion_running_cannot_start_another(tmp_path: Path) -> None:
    lab = _timed(tmp_path, _loss_gate(3.4))
    run = _trained(lab)  # run-1
    version = lab.register(fixtures.CHAT_MODEL, run, "dev")
    other = lab.register(fixtures.CHAT_MODEL, run, "dev")
    lab.promote(version.ref, Stage.STAGING, "dev", "ready")  # its gate is run-2
    for stage in (Stage.STAGING, Stage.ARCHIVED):
        with pytest.raises(ValueError, match="is running"):
            lab.promote(version.ref, stage, "dev", "changed my mind")
    _submit(lab, fixtures.host_budget_training_request())
    assert lab.queue()[-1].run_id == "run-3"  # no refused promotion's gate took a run ID
    assert lab.promote(other.ref, Stage.STAGING, "dev", "ready").id == 2  # another version may
    lab.run_until(VirtualTime(lab.now() + 600))
    assert lab.promote(version.ref, Stage.ARCHIVED, "dev", "superseded").id == 3  # once ended


def test_a_promotion_the_registry_refuses_at_its_end_ends_refused(tmp_path: Path) -> None:
    lab = _timed(tmp_path)
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    lab.promote(version.ref, Stage.STAGING, "dev", "ready")
    lab.registry.set_stage(version.ref, Stage.STAGING, "ops", lab.now(), "by hand")
    lab.run_until(VirtualTime(lab.now() + 600))
    ended = lab.promotion(1)
    assert ended.state is PromotionState.REFUSED
    assert ended.refusal is not None and "already in staging" in ended.refusal
    assert len(lab.registry.get(version.ref).history) == 1  # only the move by hand


def test_a_promotion_with_a_blank_reason_is_refused_before_any_gate_runs(
    tmp_path: Path,
) -> None:
    lab = _timed(tmp_path, _loss_gate(3.4), promotion_time=0)
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    with pytest.raises(ValueError, match="reason"):
        lab.promote(version.ref, Stage.STAGING, "dev", " ")
    with pytest.raises(ValueError, match="no promotion 1"):
        lab.promotion(1)
    _submit(lab, fixtures.host_budget_training_request())
    assert lab.queue()[0].run_id == "run-2"  # no gate took a run ID


@pytest.mark.parametrize("number", [0, 2, True, "1"])
def test_a_promotion_the_lab_did_not_start_cannot_be_read(tmp_path: Path, number: object) -> None:
    lab = _timed(tmp_path)
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    lab.promote(version.ref, Stage.STAGING, "dev", "ready")
    with pytest.raises(ValueError, match="promotion"):
        lab.promotion(number)  # pyright: ignore[reportArgumentType]


def test_a_script_with_a_negative_promotion_time_is_refused() -> None:
    with pytest.raises(ValidationError, match="promotion_time"):
        LabScript(promotion_time=-1)


def test_the_fake_lab_passes_conformance_with_promotions_that_take_time() -> None:
    _check(script=LabScript(promotion_time=600))


# The Promotion contract.


def _promotion_of(tmp_path: Path) -> tuple[Promotion, Promotion]:
    """A promotion of the trained fixture to staging, as it started and as it ended."""
    lab = _timed(tmp_path, _loss_gate(3.4))
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    started = lab.promote(version.ref, Stage.STAGING, "dev", "ready")
    lab.run_until(VirtualTime(lab.now() + 600))
    return started, lab.promotion(started.id)


def test_a_promotion_round_trips(tmp_path: Path) -> None:
    started, ended = _promotion_of(tmp_path)
    check_round_trip(started)
    check_round_trip(ended)


@pytest.mark.parametrize(
    ("which", "fields", "match"),
    [
        ("started", {"ended": VirtualTime(1)}, "running promotion has no end"),
        ("started", {"refusal": "no"}, "running promotion has no end"),
        ("ended", {"ended": None}, "no earlier than it started"),
        ("ended", {"ended": VirtualTime(0)}, "no earlier than it started"),
        ("ended", {"state": PromotionState.REFUSED}, "a refusal and no version"),
        ("ended", {"state": PromotionState.REFUSED, "version": None}, "a refusal and no version"),
        ("ended", {"state": PromotionState.REFUSED, "refusal": "no"}, "a refusal and no version"),
        ("ended", {"version": None}, "promoted version is given"),
        ("ended", {"refusal": "no"}, "promoted version is given"),
        ("ended", {"stage": Stage.PRODUCTION}, "not this promotion"),
        ("ended", {"reason": "other"}, "not this promotion"),
        ("ended", {"actor": "other"}, "not this promotion"),
        ("ended", {"gates": ()}, "not this promotion"),
        ("ended", {"override": True}, None),  # every gate passed: nothing overridden
        (
            "ended",
            {"ref": ModelVersionRef(name=fixtures.CHAT_MODEL, version=2)},
            "not chat-model:v2 moved",
        ),
    ],
)
def test_a_promotion_holds_together(
    tmp_path: Path, which: str, fields: dict[str, object], match: str | None
) -> None:
    started, ended = _promotion_of(tmp_path)
    base = dict(started if which == "started" else ended)
    if match is None:
        Promotion.model_validate({**base, **fields})
        return
    with pytest.raises(ValidationError, match=match):
        Promotion.model_validate({**base, **fields})


def test_a_running_promotion_holds_no_version(tmp_path: Path) -> None:
    started, ended = _promotion_of(tmp_path)
    with pytest.raises(ValidationError, match="running promotion has no end"):
        Promotion.model_validate({**dict(started), "version": ended.version})


def test_an_overridden_move_is_a_promotion_with_an_override(tmp_path: Path) -> None:
    lab = _gated(tmp_path, _loss_gate(3.6))
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    overridden = lab.promote(version.ref, Stage.STAGING, "lead", "known flake", override=True)
    assert _moved(overridden).history[-1].overridden
    with pytest.raises(ValidationError, match="not this promotion"):
        Promotion.model_validate({**dict(overridden), "override": False})


def test_a_promoted_version_must_have_moved(tmp_path: Path) -> None:
    _, ended = _promotion_of(tmp_path)
    assert ended.version is not None
    unmoved = ended.version.model_validate({**dict(ended.version), "history": ()})
    with pytest.raises(ValidationError, match="moved"):
        Promotion.model_validate({**dict(ended), "version": unmoved})


def test_a_promoted_version_ending_at_another_time_is_not_this_promotion(
    tmp_path: Path,
) -> None:
    _, ended = _promotion_of(tmp_path)
    assert ended.ended is not None
    with pytest.raises(ValidationError, match="not this promotion"):
        Promotion.model_validate({**dict(ended), "ended": VirtualTime(ended.ended + 1)})


def test_a_run_still_running_cannot_be_registered(tmp_path: Path) -> None:
    lab = _fake(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    _submit(lab, fixtures.proxied_training_request())
    (queued,) = lab.queue()
    with pytest.raises(ValueError, match="has not ended"):
        lab.register(fixtures.CHAT_MODEL, queued.run_id, "dev")


def test_the_lab_registers_into_the_registry_it_was_given(tmp_path: Path) -> None:
    registry = InMemoryRegistry()
    lab = _gated(tmp_path, registry=registry)
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    assert registry.versions(fixtures.CHAT_MODEL) == (version,)
    assert version.lineage.record == RunRecord.model_validate_json(
        LabDir(tmp_path).run(version.run_id).record.read_text(encoding="utf-8")
    )


def test_the_lab_reads_a_run_record_as_utf_8_whatever_the_default_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def windows_default(encoding: str | None, _stacklevel: int = 2) -> str:
        return encoding or "cp1252"

    # What pathlib asks for the encoding of a file opened without one.
    monkeypatch.setattr(io, "text_encoding", windows_default)
    monkeypatch.setattr(platform, "platform", lambda: "Línux")  # recorded as the run's platform
    tracker = _KeepingTracker()
    lab = FakeLab(
        fixtures.multi_rack_cluster(),
        LabDir(tmp_path),
        runner=FakeRunner(LabDir(tmp_path)),
        tracker=tracker,
    )
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    file = LabDir(tmp_path).run(version.run_id).record
    assert "Línux" in file.read_text(encoding="utf-8")
    assert "Línux" not in file.read_text()  # the default encoding does misread it
    assert tracker.runs[version.run_id].record.versions.platform == "Línux"
    assert version.lineage.record.versions.platform == "Línux"


def test_a_script_gating_a_stage_that_does_not_exist_is_refused() -> None:
    with pytest.raises(ValidationError, match="no stage is named"):
        LabScript(gates=FrozenMap({"beta": (_loss_gate(3.4),)}))


class _DropsTheParent(FakeLab):
    def register(
        self,
        name: ModelName,
        run_id: RunId,
        actor: str,
        *,
        checkpoint: CheckpointRef | None = None,
        parent: ModelVersionRef | None = None,
    ) -> ModelVersion:
        return super().register(name, run_id, actor, checkpoint=checkpoint)


class _PromotesWithoutAReason(FakeLab):
    def promote(
        self,
        ref: ModelVersionRef,
        stage: Stage,
        actor: str,
        reason: str,
        *,
        override: bool = False,
    ) -> Promotion:
        given = reason if not reason.strip() else "promoted"  # a blank one is still refused
        return super().promote(ref, stage, actor, given, override=override)


class _NeverEndsAPromotion(FakeLab):
    """Shows every promotion running, so refuses another promotion of any version it has
    promoted, even one whose promotion has ended."""

    def promote(
        self,
        ref: ModelVersionRef,
        stage: Stage,
        actor: str,
        reason: str,
        *,
        override: bool = False,
    ) -> Promotion:
        promoted: list[ModelVersionRef] = []
        while True:
            try:
                promoted.append(self.promotion(len(promoted) + 1).ref)
            except ValueError:
                break
        if ref in promoted:
            raise ValueError(f"a promotion of {ref} is running")
        return self.promotion(super().promote(ref, stage, actor, reason, override=override).id)

    def promotion(self, number: int) -> Promotion:
        promotion = super().promotion(number)
        running = {"state": PromotionState.RUNNING, "ended": None, "gates": ()}
        return Promotion.model_validate({**dict(promotion), **running, "version": None})


class _StartsASecondPromotion(FakeLab):
    """A second promotion of a version while one runs gives back the first."""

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
            return super().promote(ref, stage, actor, reason, override=override)
        except ValueError as error:
            if "is running" not in str(error):
                raise
            return self.promotion(1)


class _StartsAnotherStagesPromotion(FakeLab):
    """A promotion of a version to another stage while one runs gives back the first."""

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
            return super().promote(ref, stage, actor, reason, override=override)
        except ValueError as error:
            if "is running" not in str(error):
                raise
            (running,) = (p for p in self._running_promotions() if p.ref == ref)
            if stage is running.stage:
                raise
            return running

    def _running_promotions(self) -> list[Promotion]:
        promotions: list[Promotion] = []
        while True:
            try:
                promotions.append(self.promotion(len(promotions) + 1))
            except ValueError:
                return [p for p in promotions if p.state is PromotionState.RUNNING]


class _EndsAPromotionLater(FakeLab):
    """Reports an ended promotion as ending an hour after the clock's time."""

    def promotion(self, number: int) -> Promotion:
        promotion = super().promotion(number)
        if promotion.version is None or promotion.ended is None:
            return promotion
        later = VirtualTime(promotion.ended + 3600)
        version = promotion.version
        change = version.history[-1]
        moved = change.model_validate({**dict(change), "t": later})
        version = version.model_validate(
            {**dict(version), "history": (*version.history[:-1], moved)}
        )
        return Promotion.model_validate({**dict(promotion), "ended": later, "version": version})


class _ShiftsAnEndedPromotionsStart(FakeLab):
    shifts = PromotionState.PROMOTED

    def promotion(self, number: int) -> Promotion:
        promotion = super().promotion(number)
        if promotion.state is not self.shifts:
            return promotion
        return Promotion.model_validate({**dict(promotion), "started": VirtualTime(0)})


class _ShiftsARunningPromotionsStart(_ShiftsAnEndedPromotionsStart):
    shifts = PromotionState.RUNNING


class _NumbersPromotionsFromTwo(FakeLab):
    def promote(
        self,
        ref: ModelVersionRef,
        stage: Stage,
        actor: str,
        reason: str,
        *,
        override: bool = False,
    ) -> Promotion:
        promotion = super().promote(ref, stage, actor, reason, override=override)
        return self.promotion(promotion.id + 1)

    def promotion(self, number: int) -> Promotion:
        promotion = super().promotion(number - 1)
        return Promotion.model_validate({**dict(promotion), "id": number})


class _ReadsOnePromotionTooMany(FakeLab):
    """Reads the number after its last promotion's as that promotion."""

    def promotion(self, number: int) -> Promotion:
        try:
            return super().promotion(number)
        except ValueError:
            return super().promotion(number - 1)


class _RecordsAnUnknownPromotionRead(FakeLab):
    """Refuses to read an unknown promotion, but records an event."""

    def promotion(self, number: int) -> Promotion:
        try:
            return super().promotion(number)
        except ValueError:
            self._emit(NodeResumed, node=0)
            raise


class _RecordsAPromotionToItsOwnStage(FakeLab):
    """Refuses to promote a version to the stage it is in, but records an event."""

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
            return super().promote(ref, stage, actor, reason, override=override)
        except ValueError as error:
            if "is already in" in str(error):
                self._emit(NodeResumed, node=0)
            raise


class _PromotesToItsOwnStage(FakeLab):
    """Starts a promotion of a version to the stage it is in."""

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
            return super().promote(ref, stage, actor, reason, override=override)
        except ValueError as error:
            if "is already in" not in str(error):
                raise
            return Promotion(
                id=99, ref=ref, stage=stage, actor=actor, reason=reason, started=self.now()
            )


class _TakesABlankReason(FakeLab):
    def promote(
        self,
        ref: ModelVersionRef,
        stage: Stage,
        actor: str,
        reason: str,
        *,
        override: bool = False,
    ) -> Promotion:
        given = reason if reason.strip() else "unexplained"
        return super().promote(ref, stage, actor, given, override=override)


class _RegistersACheckpointPastTheEnd(FakeLab):
    """Registers a run at the step after its end's checkpoint, which it did not save."""

    def register(
        self,
        name: ModelName,
        run_id: RunId,
        actor: str,
        *,
        checkpoint: CheckpointRef | None = None,
        parent: ModelVersionRef | None = None,
    ) -> ModelVersion:
        past = [
            CheckpointRef(run_id=run_id, step=e.checkpoint.step + 1)
            for e in self.events()
            if isinstance(e, JobEnded) and e.run_id == run_id and e.checkpoint is not None
        ]
        if checkpoint not in past:
            return super().register(name, run_id, actor, checkpoint=checkpoint, parent=parent)
        version = super().register(name, run_id, actor, parent=parent)
        return version.model_validate({**dict(version), "checkpoint": checkpoint})


class _RegistersAtTheEndAnyway(FakeLab):
    """Registers a run at its end's checkpoint when asked for an earlier one it saved."""

    def register(
        self,
        name: ModelName,
        run_id: RunId,
        actor: str,
        *,
        checkpoint: CheckpointRef | None = None,
        parent: ModelVersionRef | None = None,
    ) -> ModelVersion:
        version = super().register(name, run_id, actor, checkpoint=checkpoint, parent=parent)
        (end,) = [e for e in self.events() if isinstance(e, JobEnded) and e.run_id == run_id]
        return version.model_validate({**dict(version), "checkpoint": end.checkpoint})


class _RegistersARefusedRun(FakeLab):
    """Registers its first job's run in place of one it should refuse for ``refusal``."""

    refusal: str

    def register(
        self,
        name: ModelName,
        run_id: RunId,
        actor: str,
        *,
        checkpoint: CheckpointRef | None = None,
        parent: ModelVersionRef | None = None,
    ) -> ModelVersion:
        try:
            return super().register(name, run_id, actor, checkpoint=checkpoint, parent=parent)
        except ValueError as error:
            if self.refusal not in str(error):
                raise
            return super().register(name, self.accounting()[0].run_id, actor, parent=parent)


class _RegistersAnUnknownRun(_RegistersARefusedRun):
    refusal = "the lab has no run run-"


class _RegistersAModeledRun(_RegistersARefusedRun):
    refusal = "is not a training run with a proxy"


class _RecordsARefusedRegistration(FakeLab):
    """Refuses to register what it should, but records an event."""

    def register(
        self,
        name: ModelName,
        run_id: RunId,
        actor: str,
        *,
        checkpoint: CheckpointRef | None = None,
        parent: ModelVersionRef | None = None,
    ) -> ModelVersion:
        try:
            return super().register(name, run_id, actor, checkpoint=checkpoint, parent=parent)
        except ValueError:
            self._emit(NodeResumed, node=0)
            raise


class _DropsAStoppedRunsData(FakeLab):
    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        return tuple(
            e.model_validate({**dict(e), "data": ()})
            if isinstance(e, JobEnded) and e.state is not JobState.COMPLETED
            else e
            for e in super().events(since)
        )


class _DropsAStoppedRunsEnd(FakeLab):
    """Drops the end of a job cancelled after it saved a checkpoint."""

    def events(self, since: int = 0) -> tuple[LabEvent, ...]:
        super().events(since)  # its refusals
        events = super().events()
        saved = {e.job_id for e in events if isinstance(e, JobCheckpointed)}
        shown = [
            e
            for e in events
            if not (isinstance(e, JobEnded) and e.state is JobState.CANCELLED and e.job_id in saved)
        ]
        return _shown(shown, since)


class _RegistersOnlyCompletedRuns(FakeLab):
    def register(
        self,
        name: ModelName,
        run_id: RunId,
        actor: str,
        *,
        checkpoint: CheckpointRef | None = None,
        parent: ModelVersionRef | None = None,
    ) -> ModelVersion:
        ended = [e for e in self.events() if isinstance(e, JobEnded) and e.run_id == run_id]
        if ended and ended[0].state is not JobState.COMPLETED:
            raise ValueError(f"{run_id} has not completed")
        return super().register(name, run_id, actor, checkpoint=checkpoint, parent=parent)


class _LeavesAJobOutOfAccountingByID(FakeLab):
    """Leaves job 2 out of any accounting asked for by ID that names it."""

    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        records = super().accounting(job_ids)
        if job_ids is None:
            return records
        return tuple(r for r in records if r.job_id != _PENDING)


class _AddsAJobToAccountingByID(FakeLab):
    """Adds job 3 to any accounting asked for by ID that names three jobs."""

    def accounting(self, job_ids: Iterable[JobId] | None = None) -> tuple[JobAccounting, ...]:
        records = super().accounting(job_ids)
        if job_ids is None or len(set(job_ids)) < 3:
            return records
        return (*records, *super().accounting([_UNTOUCHED]))


class _InventsAParent(FakeLab):
    """Gives a version registered without a parent one."""

    def register(
        self,
        name: ModelName,
        run_id: RunId,
        actor: str,
        *,
        checkpoint: CheckpointRef | None = None,
        parent: ModelVersionRef | None = None,
    ) -> ModelVersion:
        version = super().register(name, run_id, actor, checkpoint=checkpoint, parent=parent)
        if parent is not None:
            return version
        invented = ModelVersionRef(name=ModelName("base-model"), version=1)
        lineage = version.lineage.model_validate({**dict(version.lineage), "parent": invented})
        return version.model_validate({**dict(version), "lineage": lineage})


class _RegistersAsTheLab(FakeLab):
    """Records every version as registered by the lab, not by its actor."""

    def register(
        self,
        name: ModelName,
        run_id: RunId,
        actor: str,
        *,
        checkpoint: CheckpointRef | None = None,
        parent: ModelVersionRef | None = None,
    ) -> ModelVersion:
        version = super().register(name, run_id, actor, checkpoint=checkpoint, parent=parent)
        return version.model_validate({**dict(version), "registered_by": "lab"})


@pytest.mark.parametrize(
    ("kind", "match"),
    [
        (_LeavesAJobOutOfAccountingByID, "does not give accounting by job ID"),
        (_AddsAJobToAccountingByID, "does not give accounting by job ID"),
        (_InventsAParent, "does not register a version as asked"),
        (_RegistersAsTheLab, "does not register a version as asked"),
        (_DropsTheParent, "register a version with its parent"),
        (_DropsAStoppedRunsData, "without the data it read"),
        (_DropsAStoppedRunsEnd, "does not end a training run it cancelled"),
        (_HidesACompletedEnd, "does not end a completed training job"),
        (_RegistersOnlyCompletedRuns, "refuses to register a stopped run"),
        (_PromotesWithoutAReason, "start a promotion now, as asked"),
        (_NeverEndsAPromotion, "never ends a promotion"),
        (_NumbersPromotionsFromTwo, "number promotions from 1"),
        (_ReadsOnePromotionTooMany, "takes an unknown promotion to read"),
        (_RecordsAnUnknownPromotionRead, "records an unknown promotion to read it refused"),
        (_PromotesToItsOwnStage, "takes a promotion to the stage a version is in"),
        (_RecordsAPromotionToItsOwnStage, "records a promotion to the stage a version is in"),
        (_TakesABlankReason, "takes a promotion with a blank reason"),
        (_RegistersACheckpointPastTheEnd, "takes a checkpoint its run did not save"),
        (_RegistersAtTheEndAnyway, "does not register a checkpoint it is asked to"),
        (_RegistersAnUnknownRun, "takes an unknown run to register"),
        (_RegistersAModeledRun, "takes a Modeled run to register"),
        (_RecordsARefusedRegistration, "records an unknown run to register it refused"),
    ],
)
def test_conformance_catches_a_lab_that_registers_or_promotes_wrongly(
    kind: type[FakeLab], match: str
) -> None:
    with pytest.raises(AssertionError, match=f"^a lab .*{match}"):
        _check(kind)


_TIMED = LabScript(promotion_time=600)


@pytest.mark.parametrize(
    ("kind", "script", "match"),
    [
        (_StartsASecondPromotion, _TIMED, "takes a second promotion of a version while one runs"),
        (_ShiftsAnEndedPromotionsStart, _TIMED, "record a promotion as made"),
        (_ShiftsARunningPromotionsStart, _TIMED, "read a promotion back as it started"),
        (_StartsAnotherStagesPromotion, _TIMED, "takes a second promotion of a version"),
        (_EndsAPromotionLater, _TIMED, "ends a promotion after the clock's time"),
        (
            FakeLab,
            LabScript(gates=FrozenMap({"staging": (_loss_gate(3.4),)})),
            "records gates on a stage that has none",
        ),
        (
            FakeLab,
            LabScript(gates=FrozenMap({"production": (_loss_gate(3.6),)})),
            "refuses a promotion with no gates",
        ),
    ],
)
def test_conformance_catches_a_lab_whose_promotions_go_wrong(
    kind: type[FakeLab], script: LabScript, match: str
) -> None:
    with pytest.raises(AssertionError, match=f"^a lab .*{match}"):
        _check(kind, script)


def test_a_modeled_run_cannot_be_registered_for_want_of_a_model(tmp_path: Path) -> None:
    lab = FakeLab(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    _submit(lab, fixtures.modeled_training_request())
    lab.run_until(VirtualTime(2e8))
    (ended,) = EventLog(events=lab.events()).ended()
    with pytest.raises(ValueError, match="not a training run with a proxy"):
        lab.register(fixtures.CHAT_MODEL, ended.run_id, "dev")


_WORK = fixtures.short_training_resolution().target_estimate.run.time.magnitude
"""The short training fixture's work, in virtual seconds: four checkpoints over it."""


def _saved(lab: FakeLab) -> list[CheckpointRef]:
    return [
        e.checkpoint
        for e in lab.events()
        if isinstance(e, JobCheckpointed) and e.checkpoint is not None
    ]


def _proxy_dataset() -> DatasetSource:
    proxy = fixtures.short_training_resolution().proxy
    assert isinstance(proxy, TrainingJob)
    return proxy.dataset


def test_a_cancelled_run_ends_with_its_data_and_registers_at_its_last_checkpoint(
    tmp_path: Path,
) -> None:
    lab = _fake(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    job = _submit(lab, fixtures.short_training_request())
    lab.run_until(VirtualTime(_WORK * 0.6))  # past two quarterly checkpoints
    lab.cancel(job)
    (ended,) = EventLog(events=lab.events()).ended()
    first, last = _saved(lab)
    assert (ended.state, ended.checkpoint) == (JobState.CANCELLED, last)
    assert [r.source for r in ended.data] == [_proxy_dataset()]
    version = lab.register(fixtures.CHAT_MODEL, ended.run_id, "dev")
    assert (version.checkpoint, version.lineage.data) == (last, ended.data)
    earlier = lab.register(fixtures.CHAT_MODEL, ended.run_id, "dev", checkpoint=first)
    assert (earlier.checkpoint, earlier.lineage.data) == (first, ended.data)


def test_a_timed_out_run_ends_with_its_data_and_registers(tmp_path: Path) -> None:
    resolved = fixtures.short_training_resolution()
    limit = Value(magnitude=_WORK * 0.3, unit=Unit.S, provenance=Provenance.ASSUMED)
    limited = resolved.model_validate(
        {
            **dict(resolved),
            "resources": resolved.resources.model_validate(
                {**dict(resolved.resources), "time_limit": limit}
            ),
        }
    )

    class _Resolver:
        def resolve(self, request: JobRequest, run_id: RunId) -> ResolvedJob | Infeasible:
            return limited

    lab = FakeLab(
        fixtures.multi_rack_cluster(),
        LabDir(tmp_path),
        resolver=_Resolver(),
        runner=FakeRunner(LabDir(tmp_path)),
        tracker=InMemoryTracker(),
    )
    _submit(lab, fixtures.short_training_request())
    lab.run_until(VirtualTime(_WORK * 2))
    (ended,) = EventLog(events=lab.events()).ended()
    (saved,) = _saved(lab)
    assert (ended.state, ended.checkpoint) == (JobState.TIMEOUT, saved)
    assert [r.source for r in ended.data] == [_proxy_dataset()]
    version = lab.register(fixtures.CHAT_MODEL, ended.run_id, "dev")
    assert (version.checkpoint, version.lineage.data) == (saved, ended.data)


def test_a_run_cancelled_after_a_failure_keeps_the_data_it_read_before(tmp_path: Path) -> None:
    lab = _fake(fixtures.one_node_cluster(), LabDir(tmp_path))
    job = _submit(lab, fixtures.host_budget_training_request())
    lab.run_until(VirtualTime(1))  # a step or more in, before its first checkpoint
    lab.inject_failure(0)
    (waiting,) = lab.queue()
    assert waiting.state is JobState.PENDING  # waits for its node
    with pytest.raises(ValueError, match="has not ended"):
        lab.register(fixtures.CHAT_MODEL, waiting.run_id, "dev")
    lab.cancel(job)
    (ended,) = EventLog(events=lab.events()).ended()
    assert (ended.state, ended.checkpoint) == (JobState.CANCELLED, None)
    assert len(ended.data) == 1
    with pytest.raises(ValueError, match="saved no checkpoint"):
        lab.register(fixtures.CHAT_MODEL, ended.run_id, "dev")


def test_a_run_cancelled_before_its_first_step_ends_with_no_data(tmp_path: Path) -> None:
    lab = _fake(fixtures.multi_rack_cluster(), LabDir(tmp_path))
    job = _submit(lab, fixtures.short_training_request())
    assert [q.state for q in lab.queue()] == [JobState.RUNNING]
    lab.cancel(job)
    (ended,) = EventLog(events=lab.events()).ended()
    assert (ended.state, ended.checkpoint, ended.data) == (JobState.CANCELLED, None, ())
    with pytest.raises(ValueError, match="saved no checkpoint"):
        lab.register(fixtures.CHAT_MODEL, ended.run_id, "dev")


def test_a_promotion_to_its_own_stage_is_refused_before_any_gate_runs(tmp_path: Path) -> None:
    lab = FakeLab(
        fixtures.multi_rack_cluster(),
        LabDir(tmp_path),
        runner=FakeRunner(LabDir(tmp_path)),
        tracker=InMemoryTracker(),
        script=LabScript(gates=FrozenMap({"candidate": (_loss_gate(3.4),)})),
    )
    version = lab.register(fixtures.CHAT_MODEL, _trained(lab), "dev")
    with pytest.raises(ValueError, match="already in"):
        lab.promote(version.ref, Stage.CANDIDATE, "dev", "again")
    # No gate took a run ID: the next run gets the one after the trained run's.
    _submit(lab, fixtures.host_budget_training_request())
    assert lab.queue()[0].run_id == "run-2"


# A Real job failing on its own.


def _failing_lab(tmp_path: Path, retries: int = 0) -> tuple[FakeLab, FakeRunner]:
    runner = FakeRunner(LabDir(tmp_path))
    lab = FakeLab(
        fixtures.multi_rack_cluster(),
        LabDir(tmp_path),
        runner=runner,
        tracker=InMemoryTracker(),
        script=LabScript(real_failure_retries=retries),
    )
    return lab, runner


def _failure(lab: FakeLab) -> JobFailed:
    (failed,) = (e for e in lab.events() if isinstance(e, JobFailed))
    return failed


def test_a_run_failing_on_its_own_ends_failed_and_registers_at_its_checkpoint(
    tmp_path: Path,
) -> None:
    lab, runner = _failing_lab(tmp_path)
    job = _submit(lab, fixtures.short_training_request())
    lab.run_until(VirtualTime(_WORK * 0.35))  # past the first quarterly checkpoint
    (queued,) = lab.queue()
    runner.fail(queued.run_id, JobFailure.OOM)
    lab.run_until(VirtualTime(_WORK * 0.45))  # its next steps fail
    failed = _failure(lab)
    assert (failed.cause, failed.component, failed.node) == (JobFailure.OOM, None, None)
    assert failed.t == VirtualTime(_WORK * 0.45)
    assert failed.lost_work.magnitude == pytest.approx(_WORK * 0.2 * 128 / 3600)
    assert _kinds(EventLog(events=lab.events()).of_job(job))[-2:] == ["job_failed", "job_ended"]
    (ended,) = EventLog(events=lab.events()).ended()
    (saved,) = _saved(lab)
    assert (ended.state, ended.checkpoint) == (JobState.FAILED, saved)
    assert [r.source for r in ended.data] == [_proxy_dataset()]
    (record,) = lab.accounting()
    assert (record.state, record.failures, record.restarts) == (JobState.FAILED, 1, 0)
    assert record.end == failed.t
    assert lab.queue() == () and {n.state for n in lab.nodes()} == {NodeState.IDLE}
    version = lab.register(fixtures.CHAT_MODEL, ended.run_id, "dev")
    assert (version.checkpoint, version.lineage.data) == (saved, ended.data)


def test_a_run_failing_on_its_own_restarts_from_its_checkpoint_within_its_retries(
    tmp_path: Path,
) -> None:
    lab, runner = _failing_lab(tmp_path, retries=1)
    job = _submit(lab, fixtures.short_training_request())
    lab.run_until(VirtualTime(_WORK * 0.35))
    runner.fail(lab.queue()[0].run_id)  # a crash
    lab.run_until(VirtualTime(_WORK * 0.45))
    failed = _failure(lab)
    assert (failed.cause, failed.component, failed.node) == (JobFailure.CRASH, None, None)
    restarted = [e for e in lab.events() if isinstance(e, JobRestarted)]
    assert [(e.t, e.checkpoint) for e in restarted] == [(failed.t, _saved(lab)[0])]
    lab.run_until(VirtualTime(_WORK * 3))
    (ended,) = EventLog(events=lab.events()).ended()
    assert ended.state is JobState.COMPLETED
    (record,) = lab.accounting([job])
    assert (record.state, record.failures, record.restarts) == (JobState.COMPLETED, 1, 1)
    assert record.elapsed == pytest.approx(_WORK * 1.2)  # the 0.25 to 0.45 stretch again


def test_a_run_failing_on_its_own_past_its_retries_ends_failed(tmp_path: Path) -> None:
    lab, runner = _failing_lab(tmp_path, retries=1)
    _submit(lab, fixtures.short_training_request())
    for t in (0.35, 0.45, 0.55):  # fail, restart from 0.25, then fail again
        lab.run_until(VirtualTime(_WORK * t))
        if lab.queue():
            runner.fail(lab.queue()[0].run_id)
    (record,) = lab.accounting()
    assert (record.state, record.failures, record.restarts) == (JobState.FAILED, 2, 1)
    assert _kinds(lab.events())[-3:] == ["job_restarted", "job_failed", "job_ended"]


def test_a_node_failure_does_not_use_up_a_jobs_retries(tmp_path: Path) -> None:
    lab, runner = _failing_lab(tmp_path, retries=1)
    _submit(lab, fixtures.short_training_request())
    lab.run_until(VirtualTime(_WORK * 0.35))
    lab.inject_failure(0)
    lab.run_until(VirtualTime(_WORK * 0.35 + 3600))  # repaired, restarted
    runner.fail(lab.queue()[0].run_id)
    lab.run_until(VirtualTime(_WORK * 0.45))
    (record,) = lab.accounting()
    assert (record.state, record.failures, record.restarts) == (JobState.RUNNING, 2, 2)


def _failing_save(monkeypatch: pytest.MonkeyPatch, runner: FakeRunner, at: int) -> None:
    """Make the ``at``-th save of a training handle (from 1) fail on its own."""
    original = FakeTrainingHandle.save
    saves = 0

    def save(handle: FakeTrainingHandle) -> CheckpointRef:
        nonlocal saves
        saves += 1
        if saves == at:
            runner.fail(handle.job.run_id, JobFailure.OOM)
        return original(handle)

    monkeypatch.setattr(FakeTrainingHandle, "save", save)


def test_a_failed_checkpoint_save_saves_nothing_and_restarts_from_the_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab, runner = _failing_lab(tmp_path, retries=1)
    _failing_save(monkeypatch, runner, at=1)
    job = _submit(lab, fixtures.short_training_request())
    lab.run_until(VirtualTime(_WORK * 3))
    story = _kinds(EventLog(events=lab.events()).of_job(job))
    assert story[:4] == ["job_submitted", "job_started", "job_failed", "job_restarted"]
    assert story.count("job_checkpointed") == 3  # each quarter, after the restart
    failed = _failure(lab)
    assert failed.t == VirtualTime(_WORK * 0.25)
    assert failed.lost_work.magnitude == pytest.approx(_WORK * 0.25 * 128 / 3600)
    restarted = next(e for e in lab.events() if isinstance(e, JobRestarted))
    assert restarted.checkpoint is None
    (record,) = lab.accounting()
    assert (record.state, record.elapsed) == (JobState.COMPLETED, pytest.approx(_WORK * 1.25))


def test_a_failed_final_save_ends_the_run_failed_at_its_last_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab, runner = _failing_lab(tmp_path)
    _failing_save(monkeypatch, runner, at=4)  # three quarterly saves, then the end's
    _submit(lab, fixtures.short_training_request())
    lab.run_until(VirtualTime(_WORK * 3))
    (ended,) = EventLog(events=lab.events()).ended()
    *_, last = _saved(lab)
    assert (ended.state, ended.checkpoint, ended.t) == (JobState.FAILED, last, _WORK)
    assert _failure(lab).lost_work.magnitude == pytest.approx(_WORK * 0.25 * 128 / 3600)


@pytest.mark.parametrize(
    ("retries", "state", "elapsed"),
    [(0, JobState.FAILED, 150.0), (1, JobState.COMPLETED, 150.0 + 240.0)],
)
def test_an_eval_failing_on_its_own_is_launched_again_or_ends_failed(
    tmp_path: Path, retries: int, state: JobState, elapsed: float
) -> None:
    _trained_checkpoint(LabDir(tmp_path))
    lab, runner = _failing_lab(tmp_path, retries)
    _submit(lab, fixtures.eval_request())
    lab.run_until(VirtualTime(90))  # one of its four 60 s batches done
    runner.fail(lab.queue()[0].run_id)
    lab.run_until(VirtualTime(150))  # its second batch fails
    failed = _failure(lab)
    assert failed.lost_work.magnitude == pytest.approx(150 / 3600)  # from its start
    lab.run_until(VirtualTime(1e4))
    (ended,) = EventLog(events=lab.events()).ended()
    (record,) = lab.accounting()
    assert (ended.state, record.elapsed, record.failures) == (state, elapsed, 1)
    assert (ended.eval_result is not None) == (state is JobState.COMPLETED)


def test_a_script_with_negative_retries_is_refused() -> None:
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        LabScript(real_failure_retries=-1)
