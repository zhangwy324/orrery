"""Checks every producer of a contract runs on what it produces (ROADMAP R2)."""

import math
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from pydantic import ValidationError

from orrery.common.contracts import fixtures, standard_metrics
from orrery.common.contracts.cost import (
    SUM_TOLERANCE,
    PerformanceModel,
    ServingIterationCost,
    ServingMemory,
)
from orrery.common.contracts.events import (
    EventLog,
    JobCheckpointed,
    JobEnded,
    JobEvent,
    JobFailed,
    JobRestarted,
    JobStarted,
    JobState,
    NodeFailed,
)
from orrery.common.contracts.execution import (
    CheckpointRef,
    DataRecord,
    EvalHandle,
    EvalJob,
    EvalResult,
    FinishReason,
    JobFailure,
    RealJobFailed,
    RequestResult,
    Runner,
    ServingJob,
    ServingRequest,
    StepReport,
    TrainingHandle,
    TrainingJob,
)
from orrery.common.contracts.fake_resolver import FakeResolver
from orrery.common.contracts.hardware import ClusterSpec, Placement
from orrery.common.contracts.host import Calibration
from orrery.common.contracts.lab import ConfirmedJob, LabAPI, NodeState, Promotion, PromotionState
from orrery.common.contracts.metrics import (
    LabelName,
    MetricKind,
    MetricName,
    MetricSample,
    MetricSink,
    MetricSpec,
)
from orrery.common.contracts.registry import (
    Lineage,
    ModelName,
    ModelRegistry,
    ModelVersion,
    ModelVersionRef,
    Stage,
    StageChange,
)
from orrery.common.contracts.request import (
    DEFAULT_TOKENS_PER_PARAMETER,
    RATIO_TOLERANCE,
    Infeasible,
    JobRequest,
    Origin,
    ProxyRule,
    ResolvedJob,
    ResolvedTrainingJob,
    Resolver,
    TrainingJobRequest,
    proxy_tokens,
)
from orrery.common.contracts.runrecord import RunRecord
from orrery.common.contracts.tracking import ArtifactRef, LoggedValue, Tracker
from orrery.common.contracts.workload import (
    BatchState,
    HfModelId,
    ModelSpec,
    ParallelPlan,
    Precision,
    SequenceState,
    ServingLayout,
)
from orrery.common.core import (
    ConfigError,
    Contract,
    Derivation,
    FrozenMap,
    JobId,
    LabDir,
    Provenance,
    RunId,
    Unit,
    Value,
    VirtualTime,
    convert,
    load_config,
)


def check_round_trip(contract: Contract) -> None:
    """Raise ``AssertionError`` unless ``contract`` survives being stored and read back.

    It must read back from its JSON (one built without validation, by ``model_construct``,
    may hold what its type refuses), equal, write the same bytes again, and load equal
    through ``load_config`` (JSON text is YAML 1.2). Plain functions, so a box's tests can
    call them without a test framework of Common's choosing.
    """
    schema = type(contract)
    text = contract.model_dump_json()
    try:
        back = schema.model_validate_json(text)
    except ValidationError as e:
        raise AssertionError(f"{schema.__name__} does not read back from its JSON: {e}") from e
    if back != contract:
        raise AssertionError(f"{schema.__name__} does not read back equal from its JSON")
    if back.model_dump_json() != text:
        raise AssertionError(f"{schema.__name__} does not write the same JSON twice")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "contract.yaml"
        path.write_text(text, encoding="utf-8")
        try:
            loaded = load_config(path, schema)
        except ConfigError as e:
            raise AssertionError(f"{schema.__name__} does not load through load_config: {e}") from e
        if loaded != contract:
            raise AssertionError(f"{schema.__name__} does not load equal through load_config")


@dataclass(frozen=True)
class _TrainingCase:
    model: ModelSpec
    plan: ParallelPlan
    cluster: ClusterSpec
    placement: Placement
    calibration: Calibration
    tokens: float


def _training_cases() -> list[_TrainingCase]:
    preset = fixtures.large_dense_preset()
    multi_rack = fixtures.multi_rack_cluster()
    one_node = fixtures.one_node_cluster()
    calibration = fixtures.h100_calibration()
    return [
        _TrainingCase(
            preset.model,
            preset.plan,
            preset.cluster,
            fixtures.large_dense_placement(),
            calibration,
            convert(preset.training_tokens.magnitude, preset.training_tokens.unit, Unit.TOKENS),
        ),
        _TrainingCase(
            fixtures.moe_model(),
            ParallelPlan(
                tensor_model_parallel_size=2,
                expert_model_parallel_size=8,
                data_parallel_size=64,
                micro_batch_size=1,
                global_batch_size=512,
                seq_length=4096,
            ),
            multi_rack,
            fixtures.large_dense_placement(),
            calibration,
            1e12,
        ),
        _TrainingCase(
            fixtures.tiny_dense_model(),
            ParallelPlan(
                data_parallel_size=8, micro_batch_size=4, global_batch_size=64, seq_length=1024
            ),
            one_node,
            one_node.placement(nodes=(0,), accelerators_per_node=8),
            calibration,
            65536 * 15000,  # an exact number of steps
        ),
    ]


def _tokens(count: float) -> Value:
    return Value(magnitude=count, unit=Unit.TOKENS, provenance=Provenance.ASSUMED)


def check_performance_model(model: PerformanceModel) -> None:
    """Raise ``AssertionError`` unless ``model`` keeps the ``PerformanceModel`` contract.

    On the fixtures' models, plans and clusters, every output must survive
    ``check_round_trip``, equal inputs must give equal outputs (ARCHITECTURE P6), a run
    must build on the step it reports, cover its tokens in whole steps with none to spare,
    and charge wall time times the plan's accelerators. (More tokens then take longer: a
    run's time is its steps times a positive step total.) A memory report must give one
    entry per pipeline stage and offer no more than the accelerator's memory. A checkpoint
    cannot be written or read faster than the storage's bandwidth allows. A serving
    iteration with more cached or more new tokens cannot be faster. A replica's serving
    memory must offer no more than the accelerator's memory, and an FP8 KV cache must not
    hold fewer tokens than a BF16 one, nor TP 8 fewer than TP 4 (T43-D4). The fake passes
    it; box 2 must too (T9-D13).
    """
    for case in _training_cases():
        args = (case.model, case.plan, case.cluster, case.placement, case.calibration)
        step = model.training_step(*args)
        check_round_trip(step)
        if model.training_step(*args) != step:
            raise AssertionError("training_step gives different costs for equal inputs")
        run = model.training_run(*args, _tokens(case.tokens))
        check_round_trip(run)
        if model.training_run(*args, _tokens(case.tokens)) != run:
            raise AssertionError("training_run gives different estimates for equal inputs")
        if run.step != step:
            raise AssertionError("training_run does not build on training_step's cost")
        per_step = case.plan.tokens_per_step
        if run.steps != math.ceil(case.tokens / per_step):
            raise AssertionError(
                f"a run of {case.tokens:g} tokens takes {math.ceil(case.tokens / per_step)} "
                f"steps of {per_step}, not {run.steps}"
            )
        wall = convert(run.time.magnitude, run.time.unit, Unit.S)
        charged = convert(run.accelerator_time.magnitude, run.accelerator_time.unit, Unit.GPU_S)
        expected = wall * case.plan.world_size
        if not math.isclose(charged, expected, rel_tol=1e-9):
            raise AssertionError(
                f"a run charges {charged:g} GPU-s, not its time times {case.plan.world_size} "
                f"accelerators ({expected:g})"
            )

        report = model.memory(case.model, case.plan, case.cluster)
        check_round_trip(report)
        if model.memory(case.model, case.plan, case.cluster) != report:
            raise AssertionError("memory gives different reports for equal inputs")
        if len(report.stages) != case.plan.pipeline_model_parallel_size:
            raise AssertionError(
                f"a memory report has {len(report.stages)} stages, not the plan's "
                f"{case.plan.pipeline_model_parallel_size}"
            )
        memory = case.cluster.node.accelerator.memory
        if report.capacity.to(memory.unit).magnitude > memory.magnitude:
            raise AssertionError("a memory report offers more than the accelerator's memory")

        cost = model.checkpoint(case.model, case.plan, case.cluster)
        check_round_trip(cost)
        if model.checkpoint(case.model, case.plan, case.cluster) != cost:
            raise AssertionError("checkpoint gives different costs for equal inputs")
        storage = case.cluster.storage
        size = cost.size.to(Unit.B).magnitude
        for what, time, bandwidth in (
            ("saved", cost.save, storage.write_bandwidth),
            ("loaded", cost.load, storage.read_bandwidth),
        ):
            fastest = size / bandwidth.to(Unit.B_PER_S).magnitude
            # SUM_TOLERANCE serves here as the float rounding allowed on a bound.
            if time.to(Unit.S).magnitude < fastest * (1 - SUM_TOLERANCE):
                raise AssertionError(
                    f"a checkpoint is {what} faster than the storage's bandwidth allows"
                )

    preset = fixtures.large_dense_preset()
    layout = fixtures.large_dense_serving_layout()
    calibration = fixtures.h100_calibration()

    def serve(cached: int, new: int) -> ServingIterationCost:
        batch = BatchState(
            sequences=tuple(SequenceState(new_tokens=new, cached_tokens=cached) for _ in range(16))
        )
        return model.serving_iteration(preset.model, batch, layout, preset.cluster, calibration)

    base = serve(2048, 1)
    check_round_trip(base)
    if serve(2048, 1) != base:
        raise AssertionError("serving_iteration gives different costs for equal inputs")
    for what, more in (("cached", serve(8192, 1)), ("new", serve(2048, 512))):
        if more.total.to(Unit.S).magnitude < base.total.to(Unit.S).magnitude:
            raise AssertionError(f"a serving iteration with more {what} tokens is faster")

    def held(**fields: int | Precision) -> ServingMemory:
        laid_out = ServingLayout.model_validate({**dict(layout), **fields})
        return model.serving_memory(preset.model, laid_out, preset.cluster)

    memory = held()
    check_round_trip(memory)
    if held() != memory:
        raise AssertionError("serving_memory gives different reports for equal inputs")
    accelerator_memory = preset.cluster.node.accelerator.memory
    if memory.capacity.to(Unit.B).magnitude > accelerator_memory.to(Unit.B).magnitude:
        raise AssertionError("serving memory offers more than the accelerator's memory")
    for what, fewer, more in (
        (
            "an FP8 KV cache holds fewer tokens than a BF16 one",
            held(kv_cache_precision=Precision.BF16),
            held(kv_cache_precision=Precision.FP8),
        ),
        ("TP 8 holds fewer KV tokens than TP 4", held(tensor_parallel_size=4), held()),
    ):
        if more.kv_tokens.to(Unit.TOKENS).magnitude < fewer.kv_tokens.to(Unit.TOKENS).magnitude:
            raise AssertionError(what)


def _sample(
    spec: MetricSpec, t: float, magnitude: float, unit: Unit | None = None, **labels: str
) -> MetricSample:
    return MetricSample(
        name=spec.name,
        labels=FrozenMap(labels),
        value=Value(
            magnitude=magnitude,
            unit=spec.unit if unit is None else unit,
            provenance=Provenance.MODELED,
        ),
        t=VirtualTime(t),
    )


_GAUGE = MetricSpec(
    name=MetricName("conformance_share_ratio"),
    kind=MetricKind.GAUGE,
    unit=Unit.ONE,
    labels=(LabelName("a"), LabelName("b")),
    help="A gauge to check sinks with.",
)
_COUNTER = MetricSpec(
    name=MetricName("conformance_tokens_total"),
    kind=MetricKind.COUNTER,
    unit=Unit.TOKENS,
    help="A counter to check sinks with.",
)


def _emit_valid(sink: MetricSink, sample: MetricSample, when: str = "") -> None:
    try:
        sink.emit(sample)
    except ValueError as error:
        raise AssertionError(f"a sink refuses a valid sample{when}: {error}") from error


def check_metric_sink(make_sink: Callable[[Sequence[MetricSpec]], MetricSink]) -> None:
    """Raise ``AssertionError`` unless the sinks ``make_sink`` builds keep the sink contract.

    ``make_sink(specs)`` builds an empty sink that takes exactly the metrics ``specs``
    declares. A sink of the standard metrics must take the fixtures' samples and give them
    back whole: magnitude, band, provenance and derivation. A sink must give back what it
    was given in time order, and in emit order at equal times across series; match labels
    by exact equality on any subset of them; bound times as ``start <= t < end``; take a
    negative gauge; and refuse, with ``ValueError`` and storing nothing (not even its time),
    an undeclared metric, a sample in another unit (even of the same dimension), a missing
    or extra label, a negative counter, and a sample earlier than its series' latest. A
    query of an undeclared metric, of a label the metric lacks or of a blank label value
    raises ``ValueError``. The fake passes it; box 5 must too (T10-D8).
    """
    standard = make_sink(standard_metrics.ALL)
    for sample in (
        fixtures.gpu_utilization_sample(),
        fixtures.time_to_first_token_sample(),
        fixtures.measured_time_to_first_token_sample(),
    ):
        check_round_trip(sample)
        _emit_valid(standard, sample)
        if sample not in standard.query(sample.name):
            raise AssertionError(f"a sample of {sample.name} does not read back whole")

    sink = make_sink((_GAUGE, _COUNTER))
    if sink.query(_COUNTER.name) != ():
        raise AssertionError("a new sink has samples")
    first = _sample(_GAUGE, 0, 0.1, a="1", b="x")
    at_five = _sample(_GAUGE, 5, 0.2, a="1", b="x")
    other = _sample(_GAUGE, 2, -0.3, a="10", b="x")  # a gauge may be negative
    tie = _sample(_GAUGE, 5, 0.5, a="10", b="x")
    again_at_five = _sample(_GAUGE, 5, 0.4, a="1", b="x")
    for sample in (first, at_five, other, tie, again_at_five):
        _emit_valid(sink, sample)
    in_order = (first, other, at_five, tie, again_at_five)
    if sink.query(_GAUGE.name) != in_order:
        raise AssertionError(
            "a sink does not give samples back as given, in time order and then emit order"
        )
    for labels, expected in (
        ({"a": "1"}, (first, at_five, again_at_five)),
        ({"a": "1", "b": "x"}, (first, at_five, again_at_five)),
        ({"a": "10"}, (other, tie)),
        ({"b": "x"}, in_order),
        ({"a": "3"}, ()),
    ):
        if sink.query(_GAUGE.name, labels) != expected:
            raise AssertionError(f"a sink does not match the labels {labels} by equality")
    for start, end, expected in (
        (2, 5, (other,)),
        (5, None, (at_five, tie, again_at_five)),
        (None, 0, ()),
        (None, 2, (first,)),
    ):
        got = sink.query(
            _GAUGE.name,
            start=None if start is None else VirtualTime(start),
            end=None if end is None else VirtualTime(end),
        )
        if got != expected:
            raise AssertionError(f"a sink does not bound times as {start} <= t < {end}")

    undeclared = MetricSpec(
        name=MetricName("conformance_undeclared"),
        kind=MetricKind.GAUGE,
        unit=Unit.ONE,
        help="Not given to the sink.",
    )
    for what, sample in (
        ("an undeclared metric", _sample(undeclared, 6, 1)),
        ("a sample in another unit", _sample(_GAUGE, 6, 50, Unit.PERCENT, a="1", b="x")),
        ("a sample of another dimension", _sample(_GAUGE, 6, 1, Unit.S, a="1", b="x")),
        ("a sample missing a label", _sample(_GAUGE, 6, 0.5, a="1")),
        ("a sample with an extra label", _sample(_GAUGE, 6, 0.5, a="1", b="x", c="y")),
        ("a negative counter", _sample(_COUNTER, 6, -1)),
        ("a sample earlier than its series' latest", _sample(_GAUGE, 4, 0.5, a="1", b="x")),
    ):
        try:
            sink.emit(sample)
        except ValueError:
            pass
        else:
            raise AssertionError(f"a sink takes {what}")
        if sink.query(_GAUGE.name) != in_order or sink.query(_COUNTER.name) != ():
            raise AssertionError(f"a sink stores {what} it refused")
    # The refused samples at 6 must not have moved the series' latest past 5.
    later = _sample(_GAUGE, 5.5, 0.6, a="1", b="x")
    counted = _sample(_COUNTER, 6, 0)
    for sample in (later, counted):
        _emit_valid(sink, sample, " after refusing others")
    if sink.query(_GAUGE.name) != (*in_order, later) or sink.query(_COUNTER.name) != (counted,):
        raise AssertionError("a sink does not keep valid samples emitted after refused ones")
    for what, call in (
        ("an undeclared metric", lambda: sink.query(undeclared.name)),
        ("a label the metric lacks", lambda: sink.query(_GAUGE.name, {"c": "y"})),
        ("a blank label value", lambda: sink.query(_GAUGE.name, {"a": ""})),
    ):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError(f"a sink answers a query of {what}")


def _refuses(
    what: str, call: Callable[[], object], *readings: Callable[[], object], who: str = "a tracker"
) -> None:
    """``call`` must raise ``ValueError`` and leave every one of ``readings`` as it was."""
    before = [read() for read in readings]
    try:
        call()
    except ValueError:
        pass
    except RealJobFailed as error:
        raise AssertionError(f"{who} fails {what} instead of refusing it") from error
    else:
        raise AssertionError(f"{who} takes {what}")
    if [read() for read in readings] != before:
        raise AssertionError(f"{who} records {what} it refused")


def _takes(what: str, call: Callable[[], object], who: str = "a tracker") -> None:
    try:
        call()
    except ValueError as error:
        raise AssertionError(f"{who} refuses {what}: {error}") from error


def check_tracker(make_tracker: Callable[[], Tracker]) -> None:
    """Raise ``AssertionError`` unless the trackers ``make_tracker`` builds keep the contract.

    ``make_tracker()`` builds an empty tracker. A tracked run must keep its record and
    project; give back every logged Value whole (band, provenance, derivation), with its
    step and time, in the order logged; take several logs at one step and a key once per
    step; order times per key, so another key may log an earlier time; keep a detached
    run's logs without times; and record artifacts in order. It must refuse, with
    ``ValueError`` and recording nothing (not part of a log with several keys either): a
    second run with the same ID, a blank project, an empty log, a blank key, a negative,
    ``bool`` or ``float`` step, a step before the latest, a time before its key's latest, a
    key twice at one step, a time in a detached run or none in a run on the clock, an
    artifact path outside the run's folder or a repeated artifact name, and any log or
    artifact once the run is finished, which reads back unchanged. The fake passes it; box
    5 must too (T10-D8).
    """
    record = fixtures.tiny_dense_run_record()
    tracker = make_tracker()
    run = tracker.init(record, "attention-variants")
    if run.record != record or run.project != "attention-variants" or run.finished:
        raise AssertionError("a tracked run does not keep its record and project")
    if run.history("train/loss") != () or run.artifacts() != ():
        raise AssertionError("a new run has history")
    loss = Value(
        magnitude=3.2,
        unit=Unit.ONE,
        provenance=Provenance.MEASURED,
        band=(3.1, 3.3),
        derivation=Derivation(formula="mean over the step's tokens", source="proxy run"),
    )
    step_time = Value(magnitude=1.5, unit=Unit.S, provenance=Provenance.MODELED)
    lower = Value(magnitude=2.9, unit=Unit.ONE, provenance=Provenance.MEASURED)
    _takes(
        "a first log",
        lambda: run.log({"train/loss": loss, "perf/step_time": step_time}, 0, VirtualTime(0)),
    )
    _takes("a second log at one step", lambda: run.log({"eval/loss": loss}, 0, VirtualTime(0)))
    _takes("a later log", lambda: run.log({"train/loss": lower}, 5, VirtualTime(90)))
    # Box 4 stamps Measured values ahead of the clock (T10-D5), its own at the clock's time.
    _takes(
        "an earlier time under another key",
        lambda: run.log({"perf/step_time": step_time}, 5, VirtualTime(80)),
    )
    expected = {
        "train/loss": (
            LoggedValue(step=0, t=VirtualTime(0), value=loss),
            LoggedValue(step=5, t=VirtualTime(90), value=lower),
        ),
        "perf/step_time": (
            LoggedValue(step=0, t=VirtualTime(0), value=step_time),
            LoggedValue(step=5, t=VirtualTime(80), value=step_time),
        ),
        "eval/loss": (LoggedValue(step=0, t=VirtualTime(0), value=loss),),
        "never/logged": (),
    }
    for key, logged in expected.items():
        got = run.history(key)
        if got != logged:
            raise AssertionError(f"a run does not give back what it logged under {key!r}")
        for entry in got:
            check_round_trip(entry)

    def history() -> object:
        return {key: run.history(key) for key in (*expected, "x", "y")}

    _refuses(
        "a second run with the same ID",
        lambda: tracker.init(record, "other"),
        history,
        lambda: (run.record, run.project),
    )
    other = RunRecord.model_validate({**dict(record), "run_id": RunId("run-2")})
    _refuses("a blank project", lambda: tracker.init(other, " "), history)
    t91 = VirtualTime(91)
    bad_logs: list[tuple[str, Callable[[], object]]] = [
        ("an empty log", lambda: run.log({}, 6, t91)),
        ("a blank key", lambda: run.log({" ": loss}, 6, t91)),
        ("a blank key among others", lambda: run.log({"y": loss, " ": loss}, 6, t91)),
        ("a negative step", lambda: run.log({"x": loss}, -1, t91)),
        ("a bool step", lambda: run.log({"x": loss}, True, t91)),
        ("a float step", lambda: run.log({"x": loss}, cast(int, 6.0), t91)),
        ("a step before the latest", lambda: run.log({"x": loss}, 4, t91)),
        (
            "a time before its key's latest",
            lambda: run.log({"train/loss": loss}, 6, VirtualTime(89)),
        ),
        ("a key twice at one step", lambda: run.log({"train/loss": loss}, 5, t91)),
        (
            "a key twice at one step among others",
            lambda: run.log({"y": loss, "train/loss": loss}, 5, t91),
        ),
        ("a log with no time on the clock", lambda: run.log({"x": loss}, 6, None)),
    ]
    for what, call in bad_logs:
        _refuses(what, call, history)
    # The refusals recorded nothing: step 5 is still the latest, and "x" and "y" are new.
    _takes("a valid log after refusing others", lambda: run.log({"x": loss, "y": lower}, 5, t91))
    if run.history("x") != (LoggedValue(step=5, t=t91, value=loss),):
        raise AssertionError("a run does not take a valid log after refusing others")

    _takes("an artifact", lambda: run.log_artifact("loss-curve", "plots/loss.png"))
    _takes("a second artifact", lambda: run.log_artifact("config", "config.yaml"))
    refs = (
        ArtifactRef(name="loss-curve", path="plots/loss.png"),
        ArtifactRef(name="config", path="config.yaml"),
    )
    if run.artifacts() != refs:
        raise AssertionError("a run does not give back its artifacts in order")
    outside = (
        "/etc/passwd",
        "../x",
        "plots/../../x",
        "a\\b",
        "C:/x",
        "c:x",
        "a//b",
        "./x",
        "a/",
        "",
        "...",
        "a/b.",
        "a/b ",
        "NUL",
        "x/com1.txt",
        "NUL .txt",
        "lpt0",
    )
    for path in outside:
        _refuses(
            f"the artifact path {path!r}",
            lambda path=path: run.log_artifact("new", path),
            run.artifacts,
        )
    _refuses(
        "a repeated artifact name", lambda: run.log_artifact("config", "other.yaml"), run.artifacts
    )

    _takes(
        "a run after refusing a blank project", lambda: tracker.init(other, "attention-variants")
    )
    detached = tracker.init(
        RunRecord.model_validate({**dict(record), "run_id": RunId("run-3")}), "p"
    )
    _takes("a detached log", lambda: detached.log({"train/loss": loss}, 0, None))
    _takes("a later detached log", lambda: detached.log({"train/loss": lower}, 1, None))
    if detached.history("train/loss") != (
        LoggedValue(step=0, t=None, value=loss),
        LoggedValue(step=1, t=None, value=lower),
    ):
        raise AssertionError("a detached run does not keep its logs without times")
    for what, call in (
        ("a time in a detached run", lambda: detached.log({"x": loss}, 2, VirtualTime(5))),
        ("a step before the latest in a detached run", lambda: detached.log({"x": loss}, 0, None)),
    ):
        _refuses(what, call, lambda: (detached.history("train/loss"), detached.history("x")))
    if detached.artifacts() != ():
        raise AssertionError("two runs share their artifacts")

    before = (history(), run.artifacts(), run.record, run.project)
    run.finish()
    run.finish()
    if not run.finished:
        raise AssertionError("a finished run does not say it is finished")
    _refuses("a log once finished", lambda: run.log({"z": loss}, 7, VirtualTime(95)), history)
    _refuses("an artifact once finished", lambda: run.log_artifact("late", "x.txt"), run.artifacts)
    if (history(), run.artifacts(), run.record, run.project) != before:
        raise AssertionError("a finished run does not read back unchanged")
    if detached.finished:
        raise AssertionError("finishing a run finishes another")


def _training_reports_ok(reports: tuple[StepReport, ...], first: int, count: int) -> None:
    """``reports`` must be ``count`` training ``StepReport``s numbered on from ``first``."""
    given = cast(object, reports)  # a runner may return anything
    if not isinstance(given, tuple) or len(cast(tuple[object, ...], given)) != count:
        raise AssertionError(f"a runner does not report {count} steps as a tuple")
    for step, report in enumerate(cast(tuple[object, ...], given), start=first):
        if not isinstance(report, StepReport):
            raise AssertionError(f"a runner reports a {type(report).__name__}, not a StepReport")
        if report.step != step:
            raise AssertionError(f"a runner reports step {report.step} where step {step} ran")
        if "train/loss" not in report.values:
            raise AssertionError(f"a training step reports no train/loss at step {step}")
        check_round_trip(report)


def _relaunched(
    runner: Runner, job: TrainingJob, checkpoint: CheckpointRef, record: DataRecord, steps: int
) -> TrainingHandle:
    """Relaunch ``job`` from ``checkpoint``, check it resumes there, and run ``steps`` steps."""
    try:
        handle = runner.relaunch(job, checkpoint)
    except ValueError as error:
        raise AssertionError(
            f"a runner refuses a relaunch from {checkpoint} after refusing others: {error}"
        ) from error
    if handle.job != job or handle.steps_done != checkpoint.step or not handle.alive:
        raise AssertionError("a relaunched job does not resume at its checkpoint's step")
    if handle.data_record != record:
        raise AssertionError("a relaunched job gives another data record")
    if steps:
        _training_reports_ok(handle.step(steps), checkpoint.step + 1, steps)
    return handle


def _bad_step_counts(
    handle: TrainingHandle | EvalHandle, total: int
) -> list[tuple[str, Callable[[], object]]]:
    """Step counts a handle with 3 of ``total`` steps done must refuse."""
    return [
        ("0 steps", lambda: handle.step(0)),
        ("-1 steps", lambda: handle.step(-1)),
        ("a bool step count", lambda: handle.step(True)),
        ("a float step count", lambda: handle.step(cast(int, 2.0))),
        ("steps past the job's end", lambda: handle.step(total - 2)),
    ]


def _launched[H](what: str, call: Callable[[], H]) -> H:
    """``call`` launches a job the contract says a runner takes; a refusal fails the check."""
    try:
        return call()
    except ValueError as error:
        raise AssertionError(f"a runner refuses {what}: {error}") from error


def _check_evals(runner: Runner, lab: LabDir, end: CheckpointRef) -> None:
    """The eval half of ``check_runner``: ``end`` is the training job's saved last step."""
    who = "a runner"
    job = fixtures.tiny_dense_eval_job()
    if job.checkpoint != end:
        raise AssertionError("the eval fixture does not evaluate the training job's end")

    def files() -> list[Path]:
        return sorted(p.relative_to(lab.root) for p in lab.root.rglob("*"))

    unsaved = EvalJob.model_validate(
        {**dict(job), "checkpoint": CheckpointRef(run_id=end.run_id, step=5)}
    )
    other_model = EvalJob.model_validate({**dict(job), "model": fixtures.moe_model()})
    other_tokenizer = EvalJob.model_validate({**dict(job), "tokenizer": HfModelId("gpt2")})
    for what, bad in (
        ("an eval of a checkpoint never saved", unsaved),
        ("an eval of another model", other_model),
        ("an eval with another tokenizer", other_tokenizer),
    ):
        _refuses(what, lambda bad=bad: runner.launch(bad), files, who=who)
    handle = _launched("an eval after refusing others", lambda: runner.launch(job))
    if handle.job != job or handle.steps_done != 0 or handle.progress != 0 or not handle.alive:
        raise AssertionError("a launched eval does not start at step 0")

    def state() -> object:
        return (handle.steps_done, handle.alive, files())

    _refuses("a result before the eval is done", handle.result, state, who=who)
    _refuses("a second launch of a live eval", lambda: runner.launch(job), state, who=who)
    if job.steps != 4:
        raise AssertionError("the eval fixture does not run 4 steps")
    most = handle.step(3)
    for what, call in _bad_step_counts(handle, job.steps):
        _refuses(f"an eval of {what}", call, state, who=who)
    _refuses("a result one step before the eval is done", handle.result, state, who=who)
    reports = cast(object, most + handle.step(1))
    if not isinstance(reports, tuple) or len(cast(tuple[object, ...], reports)) != job.steps:
        raise AssertionError(f"a runner does not report {job.steps} eval steps as tuples")
    for step, report in enumerate(cast(tuple[object, ...], reports), start=1):
        if not isinstance(report, StepReport) or report.step != step:
            raise AssertionError(f"a runner does not report eval step {step} as a StepReport")
        check_round_trip(report)
    if (handle.steps_done, handle.progress) != (job.steps, 1):
        raise AssertionError("an eval run to its end is not done")
    _refuses("an eval step past its end", lambda: handle.step(1), state, who=who)
    result = handle.result()
    if not isinstance(result, EvalResult):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise AssertionError(f"a runner gives a {type(result).__name__}, not an EvalResult")
    check_round_trip(result)
    if (result.run_id, result.checkpoint, result.suite) != (job.run_id, end, job.suite):
        raise AssertionError("an eval result is not of its job's run, checkpoint and suite")
    if sorted(result.scores) != sorted(job.tasks):
        raise AssertionError("an eval result does not score each of its job's tasks")
    sources = tuple(record.source for record in result.data)
    if sources != job.datasets or any(r.tokenizer != job.tokenizer for r in result.data):
        raise AssertionError(
            "an eval result does not record its job's datasets in order with the job's tokenizer"
        )
    handle.kill()
    if handle.alive or handle.result() != result:
        raise AssertionError("a killed eval run to its end does not keep its result")
    _refuses("an eval step once killed", lambda: handle.step(1), state, who=who)
    again = _launched("an eval again once killed", lambda: runner.launch(job))
    again.step(1)
    again.kill()
    _refuses("the result of an eval killed part way", again.result, files, who=who)
    _refuses("an eval step once killed part way", lambda: again.step(1), files, who=who)


def _check_serving(runner: Runner, lab: LabDir, end: CheckpointRef) -> None:
    """The serving part of ``check_runner``: ``end`` is the training job's saved last step."""
    who = "a runner"
    job = fixtures.tiny_dense_serving_job()
    if job.checkpoint != end:
        raise AssertionError("the serving fixture does not serve the training job's end")

    def files() -> list[Path]:
        return sorted(p.relative_to(lab.root) for p in lab.root.rglob("*"))

    unsaved = ServingJob.model_validate(
        {**dict(job), "checkpoint": CheckpointRef(run_id=end.run_id, step=5)}
    )
    other_model = ServingJob.model_validate({**dict(job), "model": fixtures.moe_model()})
    other_tokenizer = ServingJob.model_validate({**dict(job), "tokenizer": HfModelId("gpt2")})
    for what, bad in (
        ("serving a checkpoint never saved", unsaved),
        ("serving another model", other_model),
        ("serving with another tokenizer", other_tokenizer),
    ):
        _refuses(what, lambda bad=bad: runner.launch(bad), files, who=who)
    handle = _launched("a serving job after refusing others", lambda: runner.launch(job))
    if handle.job != job or not handle.alive:
        raise AssertionError("a launched serving job does not keep its job, alive")
    _refuses("a second launch of a live engine", lambda: runner.launch(job), files, who=who)

    request = fixtures.serving_request()

    def served(what: str, request: ServingRequest) -> RequestResult:
        try:
            result = cast(object, handle.submit_request(request))
        except ValueError as error:
            raise AssertionError(f"a runner refuses {what}: {error}") from error
        if not isinstance(result, RequestResult):
            raise AssertionError(f"a runner gives a {type(result).__name__}, not a RequestResult")
        check_round_trip(result)
        if result.output_tokens > request.max_tokens:
            raise AssertionError(f"a runner gives {result.output_tokens} tokens for {what}")
        length = result.finish_reason is FinishReason.LENGTH
        if length and result.output_tokens != request.max_tokens:
            raise AssertionError(f"a runner finishes {what} for length short of max_tokens")
        if result.prompt_tokens + request.max_tokens > job.max_model_len:
            raise AssertionError(f"a runner serves {what} past the job's max_model_len")
        return result

    first = served("a request", request)
    again = served("a repeated request", request)
    if again.prompt_tokens != first.prompt_tokens or again.cached_prompt_tokens == 0:
        raise AssertionError("a repeated prompt is not read in part from the prefix cache")
    one = served(
        "a one-token request", ServingRequest.model_validate({**dict(request), "max_tokens": 1})
    )
    if one.tpot is not None:
        raise AssertionError("a one-token completion has a tpot")
    too_long = ServingRequest.model_validate({**dict(request), "max_tokens": job.max_model_len})
    _refuses(
        "a request past max_model_len", lambda: handle.submit_request(too_long), files, who=who
    )
    handle.kill()
    if handle.alive:
        raise AssertionError("a killed engine is alive")
    _refuses("a request once killed", lambda: handle.submit_request(request), files, who=who)
    handle.kill()
    _launched("a serving job again once killed", lambda: runner.launch(job)).kill()


def _fails(what: str, call: Callable[[], object]) -> None:
    """``call`` must raise ``RealJobFailed`` with a ``JobFailure`` reason."""
    try:
        call()
    except RealJobFailed as error:
        if not isinstance(error.reason, JobFailure):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise AssertionError(f"a runner fails {what} for {error.reason!r}") from error
        return
    except ValueError as error:
        raise AssertionError(f"a runner refuses {what} instead of failing: {error}") from error
    raise AssertionError(f"a runner does not fail {what}")


def _check_failures[R: Runner](
    make_runner: Callable[[LabDir], R], fail: Callable[[R, RunId], None]
) -> None:
    """The part of ``check_runner`` where jobs fail on their own (T47-D2 to T47-D4)."""
    who = "a runner"
    with tempfile.TemporaryDirectory() as root:
        lab = LabDir(root)
        runner = make_runner(lab)
        job = fixtures.tiny_dense_training_job()

        def files() -> list[Path]:
            return sorted(p.relative_to(lab.root) for p in lab.root.rglob("*"))

        def failing(what: str, alive: Callable[[], bool], run_id: RunId) -> None:
            fail(runner, run_id)
            if not alive():
                raise AssertionError(f"{what} is not alive before the call that fails")

        handle = _launched("a training job", lambda: runner.launch(job))
        handle.step(2)
        saved = handle.save()
        handle.step(1)
        other = TrainingJob.model_validate({**dict(job), "run_id": RunId("run-2")})
        beside = _launched(
            "a job of another run ID beside a live one", lambda: runner.launch(other)
        )
        failing("a job about to fail", lambda: handle.alive, job.run_id)
        _refuses(
            "a step count of 0 from a job about to fail",
            lambda: handle.step(0),
            lambda: (handle.steps_done, handle.alive, files()),
            who=who,
        )
        _fails("a step of a job failing on its own", lambda: handle.step(2))
        if handle.alive or handle.steps_done != 3:
            raise AssertionError("a failed job is alive or counts steps of the call that failed")
        _refuses("a step once failed", lambda: handle.step(1), files, who=who)
        _refuses("a save once failed", lambda: handle.save(), files, who=who)
        _training_reports_ok(beside.step(1), 1, 1)
        beside.kill()

        resumed = _launched("a relaunch once failed", lambda: runner.relaunch(job, saved))
        if resumed.steps_done != saved.step or not resumed.alive:
            raise AssertionError("a job relaunched once failed does not resume at its checkpoint")
        handle.kill()
        if not resumed.alive:
            raise AssertionError("killing a failed job kills its run's relaunched job")
        _training_reports_ok(resumed.step(1), saved.step + 1, 1)
        failing("a job about to fail", lambda: resumed.alive, job.run_id)
        _fails("a save of a job failing on its own", resumed.save)
        if resumed.alive or resumed.steps_done != saved.step + 1:
            raise AssertionError("a job whose save failed is alive or counts other steps")
        unsaved = CheckpointRef(run_id=job.run_id, step=saved.step + 1)
        if unsaved.path(lab).exists():
            raise AssertionError("a save that failed leaves its checkpoint folder")
        _refuses(
            "a relaunch from a save that failed",
            lambda: runner.relaunch(job, unsaved),
            files,
            who=who,
        )
        _launched("a launch once failed", lambda: runner.launch(job)).kill()

        evaluation = EvalJob.model_validate(
            {**dict(fixtures.tiny_dense_eval_job()), "checkpoint": saved}
        )
        eval_handle = _launched("an eval", lambda: runner.launch(evaluation))
        eval_handle.step(1)
        failing("an eval about to fail", lambda: eval_handle.alive, evaluation.run_id)
        _refuses(
            "an eval step count of 0 from an eval about to fail",
            lambda: eval_handle.step(0),
            lambda: (eval_handle.steps_done, eval_handle.alive, files()),
            who=who,
        )
        _fails("a step of an eval failing on its own", lambda: eval_handle.step(1))
        if eval_handle.alive or eval_handle.steps_done != 1:
            raise AssertionError("a failed eval is alive or counts batches of the call that failed")
        _refuses("an eval step once failed", lambda: eval_handle.step(1), files, who=who)
        _refuses("the result of an eval failed part way", eval_handle.result, files, who=who)
        again = _launched("an eval again once failed", lambda: runner.launch(evaluation))
        eval_handle.kill()
        if not again.alive:
            raise AssertionError("killing a failed eval kills its run's new eval")
        again.kill()

        serving = ServingJob.model_validate(
            {**dict(fixtures.tiny_dense_serving_job()), "checkpoint": saved}
        )
        engine = _launched("a serving job", lambda: runner.launch(serving))
        request = fixtures.serving_request()
        engine.submit_request(request)
        too_long = ServingRequest.model_validate(
            {**dict(request), "max_tokens": serving.max_model_len}
        )
        failing("an engine about to fail", lambda: engine.alive, serving.run_id)
        _refuses(
            "a request past max_model_len to an engine about to fail",
            lambda: engine.submit_request(too_long),
            lambda: (engine.alive, files()),
            who=who,
        )
        _fails("a request to an engine failing on its own", lambda: engine.submit_request(request))
        if engine.alive:
            raise AssertionError("a failed engine is alive")
        _refuses("a request once failed", lambda: engine.submit_request(request), files, who=who)
        restarted = _launched("a serving job again once failed", lambda: runner.launch(serving))
        engine.kill()
        if not restarted.alive:
            raise AssertionError("killing a failed engine kills its run's new engine")
        restarted.kill()


def _check_runs(make_runner: Callable[[LabDir], Runner]) -> None:
    """The part of ``check_runner`` where no job fails on its own."""
    who = "a runner"
    with tempfile.TemporaryDirectory() as root:
        lab = LabDir(root)
        runner = make_runner(lab)
        job = fixtures.tiny_dense_training_job()
        handle = _launched("a training job", lambda: runner.launch(job))
        if handle.job != job or handle.steps_done != 0 or handle.progress != 0 or not handle.alive:
            raise AssertionError("a launched job does not start at step 0")
        record = handle.data_record
        check_round_trip(record)
        if record.source != job.dataset or record.tokenizer != job.tokenizer:
            raise AssertionError("a data record is not of the job's dataset and tokenizer")

        def files() -> list[Path]:
            return sorted(p.relative_to(lab.root) for p in lab.root.rglob("*"))

        def state() -> object:
            return (handle.steps_done, handle.alive, files())

        _training_reports_ok(handle.step(3), 1, 3)
        # A tuple, as pyright keeps the property narrowed to 0 from the check above.
        if (handle.steps_done, round(handle.progress, 9)) != (3, 0.3):
            raise AssertionError("a runner's progress does not count its steps")
        for what, call in _bad_step_counts(handle, job.steps):
            _refuses(what, call, state, who=who)
        early = handle.save()
        if early != CheckpointRef(run_id=job.run_id, step=3):
            raise AssertionError(f"a runner saves {early} at step 3")
        if not early.path(lab).is_dir() or not any(early.path(lab).iterdir()):
            raise AssertionError("a checkpoint is not saved in its folder in the lab directory")
        if handle.save() != early:
            raise AssertionError("saving twice at one step gives two checkpoints")
        _refuses("a second launch of a live run", lambda: runner.launch(job), state, who=who)
        _refuses("a relaunch of a live run", lambda: runner.relaunch(job, early), state, who=who)
        other = TrainingJob.model_validate({**dict(job), "run_id": RunId("run-2")})
        beside = _launched(
            "a job of another run ID beside a live one", lambda: runner.launch(other)
        )
        _training_reports_ok(beside.step(1), 1, 1)
        beside.kill()
        # An eval of a live training run's checkpoint runs beside it (FR-TR-5), holding its own
        # run ID against a training job of that ID.
        periodic = EvalJob.model_validate(
            {**dict(fixtures.tiny_dense_eval_job()), "checkpoint": early}
        )
        during = _launched("an eval of a live run's checkpoint", lambda: runner.launch(periodic))
        clash = TrainingJob.model_validate({**dict(job), "run_id": periodic.run_id})
        _refuses(
            "a training job of a live eval's run ID", lambda: runner.launch(clash), state, who=who
        )
        during.step(1)
        during.kill()
        handle.step(4)
        later = handle.save()
        handle.step(1)
        handle.kill()
        if handle.alive:
            raise AssertionError("a killed job is alive")
        _refuses("a step once killed", lambda: handle.step(1), state, who=who)
        _refuses("a save once killed", lambda: handle.save(), state, who=who)
        handle.kill()

        changed = TrainingJob.model_validate({**dict(job), "seed": job.seed + 1})
        unsaved = CheckpointRef(run_id=job.run_id, step=5)
        bad_relaunches: list[tuple[str, Callable[[], object]]] = [
            ("another run's checkpoint", lambda: runner.relaunch(other, early)),
            ("a checkpoint never saved", lambda: runner.relaunch(job, unsaved)),
            ("a checkpoint saved by another job", lambda: runner.relaunch(changed, early)),
        ]
        for what, call in bad_relaunches:
            _refuses(what, call, files, who=who)

        _relaunched(runner, job, early, record, 2).kill()
        last = _relaunched(runner, job, later, record, job.steps - later.step)
        if last.steps_done != job.steps or last.progress != 1 or not last.alive:
            raise AssertionError("a job run to its end is not done and alive")
        _refuses("a step past the end", lambda: last.step(1), lambda: last.steps_done, who=who)
        end = last.save()
        if end != CheckpointRef(run_id=job.run_id, step=job.steps):
            raise AssertionError(f"a runner saves {end} at the job's end")
        last.kill()
        at_end = _relaunched(runner, job, end, record, 0)
        if at_end.progress != 1:
            raise AssertionError("a relaunch from the job's end does not resume there")
        at_end.kill()
        _check_evals(runner, lab, end)
        _check_serving(runner, lab, end)


def check_runner[R: Runner](
    make_runner: Callable[[LabDir], R], fail: Callable[[R, RunId], None]
) -> None:
    """Raise ``AssertionError`` unless the runners ``make_runner`` builds keep the contract.

    ``make_runner(lab)`` builds a runner working in the empty lab directory ``lab``, a
    temporary one the check makes; ``fail(runner, run_id)`` makes the live job of ``run_id``
    fail on its own at its next working call, as an OOM or a crash would
    (``FakeRunner.fail``; box 3's may kill the job's worker, T47-D4). On the tiny dense
    training job, a handle must start at step 0 with progress 0; report each step it runs as
    a ``StepReport`` numbered on from the steps done, with the step's ``train/loss`` and
    only Measured Values, that round-trips; save a checkpoint at the steps done into its
    folder in the lab directory, once per step however often saved, written when ``save``
    returns; give a data record of the job's dataset and tokenizer; run a job of another run
    ID at the same time; refuse every step and save once killed, a second kill doing
    nothing; and relaunch the same job from a checkpoint at its step, an earlier or later
    one, or one saved at the end, where progress is 1. It must refuse, with ``ValueError``
    and changing nothing in the lab directory or the handle: a step count of 0, below 0, a
    ``bool``, a ``float`` or one passing the job's end; a launch or relaunch while a live
    handle runs the run ID; and a relaunch from another run's checkpoint, one never saved,
    or one saved by another job of the run ID. It need not measure the same Values again
    after a relaunch (T11-D13). Then, on the tiny dense eval of that job's last checkpoint,
    an eval must start at step 0, report each batch as a ``StepReport``, and once done give
    a result of its run, checkpoint and suite scoring each task and recording each of its
    datasets in order, each with the job's tokenizer, kept after a kill; run beside a live
    training job whose checkpoint it evaluates, holding its run ID against a training job;
    it must refuse a result before it is done (killed part way included), steps as a
    training job does, a second launch while live, and an eval of a checkpoint never saved
    or of another model or tokenizer; and it must take a launch again once killed. Then,
    serving that checkpoint, an engine must answer a request with at most ``max_tokens``
    tokens, ``length`` only when it gives ``max_tokens``, read a repeated prompt in part
    from its prefix cache, and give no tpot for one token; it must refuse a request past
    ``max_model_len``, a request once killed, a second launch while live, and serving a
    checkpoint never saved or of another model or tokenizer; and it must take a launch again
    once killed. Then, with ``fail``, a training step or save, an eval step and a request
    must raise ``RealJobFailed`` with a ``JobFailure`` reason, after refusing a call the
    contract refuses, the handle alive and holding its run ID until then; afterwards the
    handle is not alive, its steps done as before the call and every later call refused, and
    a kill of it does nothing, even to the job its run starts again; a job of another run ID
    runs on; a save that failed leaves no checkpoint folder; and the run ID is free, so a
    training job relaunches from its last checkpoint and every kind launches again. A
    ``RealJobFailed`` where the check expects a refusal or a result fails it with
    ``AssertionError``. The fake passes it; box 3 must too.
    """
    try:
        _check_runs(make_runner)
        _check_failures(make_runner, fail)
    except RealJobFailed as error:
        raise AssertionError(f"a runner fails a call it should take or refuse: {error}") from error


def _ratio(tokens: float, parameters: Value) -> float:
    return tokens / parameters.magnitude


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=RATIO_TOLERANCE)


def _check_training(
    request: TrainingJobRequest, result: ResolvedTrainingJob, expected: ResolvedTrainingJob
) -> None:
    what = f"the resolution of {request!r}"
    if result.fidelity is not expected.fidelity:
        raise AssertionError(f"{what} runs at {result.fidelity}, not {expected.fidelity}")
    named = request.target.preset is not None
    target_tokens = convert(
        result.target.training_tokens.magnitude, result.target.training_tokens.unit, Unit.TOKENS
    )
    target_ratio = _ratio(target_tokens, result.target_estimate.parameters)
    for field in type(result.target).model_fields:
        origin = result.origin("target", field)
        if named and origin is not Origin.USER and origin is not Origin.PRESET:
            raise AssertionError(f"{what} does not take target.{field} from the preset")
        if origin is Origin.PRESET and getattr(result.target, field) != getattr(
            expected.target, field
        ):
            raise AssertionError(f"{what} takes target.{field} from another preset")
    if result.origin("target", "training_tokens") is Origin.DEFAULT and not _close(
        target_ratio, DEFAULT_TOKENS_PER_PARAMETER
    ):
        raise AssertionError(f"{what} trains the target on {target_ratio:g} tokens per parameter")
    relaxed = {c.rule for c in result.conflicts}
    if relaxed != {c.rule for c in expected.conflicts}:
        raise AssertionError(f"{what} relaxes {sorted(relaxed)}, not as the fixture does")
    proxy, estimate = result.proxy, result.proxy_estimate
    if proxy is None or estimate is None:
        return
    tokens = proxy_tokens(proxy)
    ratio = _ratio(tokens, estimate.parameters)
    if not named and request.target.model is None:
        same = (result.target.model, result.target.plan, target_tokens, result.target.cluster)
        if same != (proxy.model, proxy.plan, tokens, expected.target.cluster):
            raise AssertionError(f"{what} has no target, yet its target is not the proxy")
    p = request.proxy
    if p.training_tokens is None and p.tokens_per_parameter is None:
        steps_origin = result.origin("proxy", "steps")
        kept = DEFAULT_TOKENS_PER_PARAMETER if steps_origin is Origin.DEFAULT else target_ratio
        if ProxyRule.TOKENS_PER_PARAMETER not in relaxed and not _close(ratio, kept):
            raise AssertionError(
                f"{what} trains the proxy on {ratio:g} tokens per parameter, not {kept:g}"
            )
    for conflict in result.conflicts:
        if conflict.rule is ProxyRule.TOKENS_PER_PARAMETER and not _close(
            conflict.used.magnitude, ratio
        ):
            raise AssertionError(f"{what} reports a ratio it does not train the proxy on")


def check_resolver(resolver: Resolver) -> None:
    """Raise ``AssertionError`` unless ``resolver`` keeps the rules of request completion.

    On every request fixture (``fixtures.resolutions``), resolved under
    ``fixtures.RESOLVER_RUN_ID``, the result must round-trip, be of the request given, and
    be the same kind as the fixture's: a resolved job, or an infeasible request whose
    nearest request resolves. Resolving again must give the same result, and under
    another run ID the same result with a proxy of that ID. A resolved job must run at the fixture's
    fidelity and relax the same rules; take every target value the user did not set from
    the preset the request names, as the fixture does, and mark no value preset when it
    names none; train a target whose tokens are a default on 20 tokens per parameter; with
    no target, make the target the proxy (model, plan and tokens) on the host cluster the
    fixture names; and train the proxy on
    the target's tokens per parameter (20 when that is a default) unless the request sets
    its tokens or the rule is relaxed, any conflict on it giving the ratio used. An eval
    or serving job must run the model and tokenizer its checkpoint was trained with, and
    a serving job up to the fixture's context, its model's (``ServingJob`` refuses more).
    The types themselves hold the rest: user values kept and marked, every field marked,
    derived proxy fields set by rules, memory that fits, and a time budget that limits.
    It checks the rules, not box 2's numbers (T12-D8). The fake passes it; box 4 must too.
    """
    for request, expected in fixtures.resolutions():
        result = resolver.resolve(request, fixtures.RESOLVER_RUN_ID)
        check_round_trip(result)
        if result.request != request:
            raise AssertionError(f"a resolver resolves {request!r} into another request")
        if type(result) is not type(expected):
            raise AssertionError(
                f"a resolver gives a {type(result).__name__} for {request!r}, "
                f"not a {type(expected).__name__}"
            )
        if resolver.resolve(request, fixtures.RESOLVER_RUN_ID) != result:
            raise AssertionError(f"a resolver resolves {request!r} differently twice")
        if isinstance(result, Infeasible):
            nearest = resolver.resolve(result.nearest, fixtures.RESOLVER_RUN_ID)
            if isinstance(nearest, Infeasible):
                raise AssertionError(f"the nearest request to {request!r} is infeasible too")
            continue
        assert not isinstance(expected, Infeasible)
        if result.proxy is not None:
            if result.proxy.run_id != fixtures.RESOLVER_RUN_ID:
                raise AssertionError("a resolver's proxy does not run under the ID given")
            other = resolver.resolve(request, RunId("run-7"))
            if isinstance(other, Infeasible) or other.proxy is None:
                raise AssertionError(f"a resolver resolves {request!r} by its run ID")
            if other.proxy.run_id != RunId("run-7"):
                raise AssertionError("a resolver's proxy does not run under the ID given")
            back = other.proxy.model_validate(
                {**dict(other.proxy), "run_id": fixtures.RESOLVER_RUN_ID}
            )
            if other.model_validate({**dict(other), "proxy": back}) != result:
                raise AssertionError(f"a resolver resolves {request!r} otherwise by its run ID")
        if isinstance(result, ResolvedTrainingJob):
            assert isinstance(request, TrainingJobRequest)
            assert isinstance(expected, ResolvedTrainingJob)
            _check_training(request, result, expected)
            continue
        assert not isinstance(expected, ResolvedTrainingJob)
        for field in ("model", "tokenizer"):
            if getattr(result.proxy, field) != getattr(expected.proxy, field):
                raise AssertionError(
                    f"the resolution of {request!r} does not take its {field} from the "
                    "checkpoint's run"
                )
        if isinstance(result.proxy, ServingJob):
            assert isinstance(expected.proxy, ServingJob)
            if result.proxy.max_model_len != expected.proxy.max_model_len:
                raise AssertionError(
                    f"the resolution of {request!r} sets max_model_len to "
                    f"{result.proxy.max_model_len}, not {expected.proxy.max_model_len}, "
                    "its model's context"
                )


def check_registry(make_registry: Callable[[], ModelRegistry]) -> None:
    """Raise ``AssertionError`` unless the registries ``make_registry`` builds keep the contract.

    ``make_registry()`` builds an empty registry. It must number each name's versions from 1
    in the order registered, apart from other names; register each as a candidate with its
    checkpoint, lineage, actor and time; give back what it registered (``get``, ``versions``,
    ``names``); and move a version between any
    two stages, recording each change whole, gates included, and an override of a failed
    gate. It must refuse, with ``ValueError`` and recording nothing: a checkpoint of another
    run than the lineage's record, an unregistered parent, a blank actor, a version not
    registered, a move to the version's own stage, a blank reason, a time before the
    version's latest change, a failed gate without an override, an override with no
    failed gate, and a gate on another checkpoint; ``get`` of a version not registered
    raises ``KeyError``. ``InMemoryRegistry`` passes it; box 5 must too.
    """
    who = "a registry"
    registry = make_registry()
    expected = fixtures.tiny_dense_model_version()
    lineage, checkpoint = expected.lineage, expected.checkpoint
    name, t = fixtures.CHAT_MODEL, expected.registered_at
    if registry.names() != () or registry.versions(name) != ():
        raise AssertionError("a new registry holds versions")
    first = registry.register(name, checkpoint, lineage, "release-manager", t)
    if first != expected or first.stage is not Stage.CANDIDATE:
        raise AssertionError("a registry does not register a version as given, a candidate")
    check_round_trip(first)
    v1 = first.ref
    parented = Lineage.model_validate({**dict(lineage), "parent": v1})
    second = registry.register(name, checkpoint, parented, "researcher", VirtualTime(4000))
    other_name = ModelName("assistant-model")  # sorts first, registered second
    other = registry.register(other_name, checkpoint, lineage, "researcher", VirtualTime(4100))
    if (second.version, other.version) != (2, 1):
        raise AssertionError("a registry does not number each name's versions from 1")
    if registry.names() != (other_name, name):
        raise AssertionError("a registry does not give back its names, sorted")
    if registry.versions(name) != (first, second) or registry.get(second.ref) != second:
        raise AssertionError("a registry does not give back the versions it registered")

    def everything() -> object:
        return (registry.names(), *(registry.versions(n) for n in (name, other_name)))

    run2 = CheckpointRef(run_id=RunId("run-2"), step=10)
    unregistered = ModelVersionRef(name=name, version=9)
    orphan = Lineage.model_validate(
        {**dict(lineage), "parent": ModelVersionRef(name=ModelName("base-model"), version=1)}
    )
    staged = fixtures.staged_model_version().history[0]
    gate, failed = fixtures.passing_gate_result(), fixtures.failing_gate_result()
    elsewhere = gate.model_validate(
        {
            **dict(gate),
            "result": gate.result.model_validate({**dict(gate.result), "checkpoint": run2}),
        }
    )
    refusals: list[tuple[str, Callable[[], object]]] = [
        (
            "a checkpoint of another run than its lineage",
            lambda: registry.register(name, run2, lineage, "a", t),
        ),
        ("an unregistered parent", lambda: registry.register(name, checkpoint, orphan, "a", t)),
        ("a blank actor", lambda: registry.register(name, checkpoint, lineage, " ", t)),
        (
            "a move of a version not registered",
            lambda: registry.set_stage(unregistered, Stage.STAGING, "a", t, "why"),
        ),
        (
            "a move to the version's own stage",
            lambda: registry.set_stage(v1, Stage.CANDIDATE, "a", t, "why"),
        ),
        ("a blank reason", lambda: registry.set_stage(v1, Stage.STAGING, "a", t, " ")),
        (
            "a move before the version was registered",
            lambda: registry.set_stage(v1, Stage.STAGING, "a", VirtualTime(3599), "why"),
        ),
        (
            "a failed gate without an override",
            lambda: registry.set_stage(v1, Stage.STAGING, "a", t, "why", (gate, failed)),
        ),
        (
            "an override with no failed gate",
            lambda: registry.set_stage(v1, Stage.STAGING, "a", t, "why", (gate,), True),
        ),
        (
            "a gate on another checkpoint",
            lambda: registry.set_stage(v1, Stage.STAGING, "a", t, "why", (elsewhere,)),
        ),
    ]
    for what, call in refusals:
        _refuses(what, call, everything, who=who)
    try:
        registry.get(unregistered)
    except KeyError:
        pass
    else:
        raise AssertionError("a registry gets a version not registered")

    moved = registry.set_stage(
        v1, Stage.STAGING, staged.actor, staged.t, staged.reason, staged.gates
    )
    if moved != fixtures.staged_model_version() or registry.get(v1) != moved:
        raise AssertionError("a registry does not record a stage change whole")
    later = VirtualTime(9000)
    _refuses(
        "a move before the version's latest change",
        lambda: registry.set_stage(v1, Stage.PRODUCTION, "a", VirtualTime(7199), "why"),
        everything,
        who=who,
    )
    overridden = registry.set_stage(
        v1, Stage.PRODUCTION, "release-manager", later, "known regression", (failed,), True
    )
    archived = registry.set_stage(v1, Stage.ARCHIVED, "release-manager", later, "superseded")
    back = registry.set_stage(v1, Stage.CANDIDATE, "researcher", later, "re-evaluate")
    expected_history = (
        staged,
        StageChange(
            from_stage=Stage.STAGING,
            to_stage=Stage.PRODUCTION,
            actor="release-manager",
            t=later,
            reason="known regression",
            gates=(failed,),
            overridden=True,
        ),
        StageChange(
            from_stage=Stage.PRODUCTION,
            to_stage=Stage.ARCHIVED,
            actor="release-manager",
            t=later,
            reason="superseded",
        ),
        StageChange(
            from_stage=Stage.ARCHIVED,
            to_stage=Stage.CANDIDATE,
            actor="researcher",
            t=later,
            reason="re-evaluate",
        ),
    )
    if (overridden.stage, archived.stage, back.stage) != (
        Stage.PRODUCTION,
        Stage.ARCHIVED,
        Stage.CANDIDATE,
    ) or back.history != expected_history:
        raise AssertionError("a registry does not record every stage change in order")
    # Several versions of a name may share a stage (T13-D3).
    _takes(
        "a second version in production",
        lambda: registry.set_stage(second.ref, Stage.PRODUCTION, "a", later, "why"),
        who=who,
    )
    _takes(
        "the first back in production",
        lambda: registry.set_stage(v1, Stage.PRODUCTION, "a", later, "why"),
        who=who,
    )
    final = registry.get(v1)
    if not isinstance(final, ModelVersion):  # pyright: ignore[reportUnnecessaryIsInstance]
        raise AssertionError("a registry does not give back a ModelVersion")
    check_round_trip(final)


def _resolved(lab: LabAPI, request: JobRequest) -> ResolvedJob:
    result = lab.resolve(request)
    if isinstance(result, Infeasible):
        raise AssertionError(f"a lab finds a request fixture infeasible: {result.reason}")
    return result


def _event_log(lab: LabAPI, who: str) -> EventLog:
    """``lab``'s events as an ``EventLog``; raise ``AssertionError`` if they do not make one."""
    try:
        return EventLog(events=lab.events())
    except ValidationError as error:
        raise AssertionError(f"{who}'s events do not make an EventLog: {error}") from error


def _end_of(log: EventLog, job: JobId, broken: str) -> JobEnded:
    """``job``'s end in ``log``; raise ``AssertionError(broken)`` if it has none."""
    for ended in log.ended():
        if ended.job_id == job:
            return ended
    raise AssertionError(broken)


def _check_accounting_against_events(lab: LabAPI, who: str) -> None:
    log = _event_log(lab, who)
    for record in lab.accounting():
        story = log.of_job(record.job_id)
        if not story or story[0].t != record.submit or story[0].run_id != record.run_id:
            raise AssertionError(f"job {record.job_id}'s accounting does not match its submission")
        starts = [e for e in story if isinstance(e, JobStarted)]
        ends = [e for e in story if isinstance(e, JobEnded)]
        if (starts[0].t if starts else None) != record.start:
            raise AssertionError(f"job {record.job_id}'s accounting does not match its start")
        if ends:
            if (ends[0].t, ends[0].state) != (record.end, record.state):
                raise AssertionError(f"job {record.job_id}'s accounting does not match its end")
        elif record.end is not None or record.state.ended:
            raise AssertionError(f"job {record.job_id}'s accounting ends a job that has not")
        failures = sum(isinstance(e, JobFailed) for e in story)
        restarts = sum(isinstance(e, JobRestarted) for e in story)
        if (record.failures, record.restarts) != (failures, restarts):
            raise AssertionError(f"job {record.job_id}'s accounting miscounts its failures")
        if starts and record.accelerators != starts[0].placement.accelerator_count:
            raise AssertionError(f"job {record.job_id}'s accounting miscounts its accelerators")
        if starts and ends and ends[0].t > starts[0].t and record.accelerator_time.magnitude <= 0:
            raise AssertionError(f"job {record.job_id}'s accounting charges it no accelerator time")


def check_lab_api(
    make_lab: Callable[[ClusterSpec, LabDir], LabAPI], fail: Callable[[LabAPI, RunId], None]
) -> None:
    """Raise ``AssertionError`` unless the labs ``make_lab`` builds keep the ``LabAPI`` contract.

    ``make_lab(cluster, lab_dir)`` builds a lab at time 0 over ``cluster`` in an empty
    ``lab_dir``, able to run the request fixtures, Real ones included, with no gates on its
    stages. ``fail(lab, run_id)`` makes the live Real job of ``run_id`` in ``lab`` fail on its
    own at its proxy's next working call, as ``check_runner``'s hook does (T63-D3). The Real
    jobs run are the short fixtures and the conflicting one: no check needs a long proxy, only
    steps run before a node fails and before a checkpoint (T80-D1). On the multi-rack
    fixture cluster, a lab must:

    - resolve each fixture under a new run ID;
    - refuse to confirm a job without accepting the defaults it uses, or the conflicts it has;
    - refuse to submit a job it did not resolve, or one already submitted;
    - number jobs from 1, and list pending and running jobs, and allocated nodes, consistently;
    - record events that make an ``EventLog`` and that ``events(since)`` slices;
    - refuse a past time, an unknown node, a node already down, and an ended or unknown job
      to cancel;
    - cancel a pending and a running job, freeing its nodes;
    - fail the node of a running job that has run steps but may have saved none, and restart
      the job;
    - end every job, once, by the time its work is long done, completing the restarted job
      and each it never cancels or fails;
    - keep accounting that agrees with its events and charges every job that ran
      accelerator time;
    - number snapshots from 1 at the clock's time;
    - refuse to register an unknown run, a Modeled one, one that has not ended, one that
      saved no checkpoint, or a checkpoint its run did not save;
    - register a completed run with its proxy's model, its end's checkpoint and data, and
      its record; with a parent; and at an earlier checkpoint it saved, if it saved one;
    - end a training run cancelled after it saved a checkpoint with the data it read, and
      register it at that checkpoint with that data (the check advances the clock in
      doubling steps, so a Real training run must save a checkpoint before half its time);
    - start promoting a version now, as asked, refusing an unregistered version, the stage
      it is in, a blank reason, an unknown promotion number and, while one runs, another
      promotion of the version; and end it promoted, at its end, with the version moved
      (the check advances the clock in doubling steps until it ends, T58-D7);
    - record a Real training run made to fail on its own after a checkpoint as a
      ``JobFailed`` with its ``JobFailure`` reason and some lost work, then either restart
      it from that checkpoint, at once or once it gets nodes, and complete it, or end it
      ``FAILED``, off its queue and nodes, with that checkpoint and the data it read, and
      register it there; its accounting agreeing.

    On the one-node fixture cluster it must refuse a job asking for more nodes than that.
    Every refusal is a ``ValueError`` that changes nothing; a ``RealJobFailed`` out of a lab
    call fails the check.
    """
    who = "a lab"
    with tempfile.TemporaryDirectory() as root:
        small = make_lab(fixtures.one_node_cluster(), LabDir(Path(root) / "small"))
        big = small.resolve(fixtures.modeled_training_request())
        if isinstance(big, Infeasible):
            raise AssertionError("a lab finds a request fixture infeasible")
        _refuses(
            "a job asking for more nodes than it has",
            lambda: small.submit(small.confirm(big, accept_defaults=True)),
            small.events,
            small.queue,
            who=who,
        )
        lab = make_lab(fixtures.multi_rack_cluster(), LabDir(Path(root) / "lab"))
        try:
            _check_lab(lab, who)
            _check_real_failure(lab, fail, who)
        except RealJobFailed as error:
            raise AssertionError(
                f"{who} lets a job's own failure out of a call: {error}"
            ) from error


def _check_lab(lab: LabAPI, who: str) -> None:
    def state() -> object:
        return (lab.now(), lab.events(), lab.queue(), lab.nodes(), lab.accounting())

    if lab.now() != VirtualTime(0) or lab.events() or lab.queue() or lab.accounting():
        raise AssertionError("a new lab has a history")
    if [n.node for n in lab.nodes()] != list(range(fixtures.multi_rack_cluster().node_count)):
        raise AssertionError("a lab does not list its cluster's nodes")

    real = _resolved(lab, fixtures.short_training_request())
    modeled = _resolved(lab, fixtures.modeled_training_request())
    conflicting = _resolved(lab, fixtures.conflicting_budget_training_request())
    small = _resolved(lab, fixtures.short_host_training_request())
    run_ids = [r.proxy.run_id for r in (real, conflicting, small) if r.proxy is not None]
    if len(set(run_ids)) != 3:
        raise AssertionError("a lab does not resolve each request under a new run ID")

    for what, call in (
        ("a job using defaults it was not told to accept", lambda: lab.confirm(real)),
        (
            "a job with a conflict it was not told to accept",
            lambda: lab.confirm(conflicting, accept_defaults=True),
        ),
    ):
        _refuses(what, call, state, who=who)
    foreign = FakeResolver().resolve(fixtures.short_training_request(), RunId("run-99"))
    assert not isinstance(foreign, Infeasible)
    _refuses(
        "a job it did not resolve",
        lambda: lab.submit(ConfirmedJob(resolved=foreign, accept_defaults=True)),
        state,
        who=who,
    )

    first = lab.submit(lab.confirm(real, accept_defaults=True))
    _refuses(
        "a job already submitted",
        lambda: lab.submit(lab.confirm(real, accept_defaults=True)),
        state,
        who=who,
    )
    second = lab.submit(lab.confirm(modeled, accept_defaults=True))
    third = lab.submit(lab.confirm(small, accept_defaults=True))
    fourth = lab.submit(lab.confirm(conflicting, accept_defaults=True, accept_conflicts=True))
    if (first, second, third, fourth) != (JobId(1), JobId(2), JobId(3), JobId(4)):
        raise AssertionError("a lab does not number its jobs from 1")
    queued = lab.queue()
    if [q.job_id for q in queued] != [first, second, third, fourth]:
        raise AssertionError("a lab does not list every pending and running job, by ID")
    running = {q.job_id: q for q in queued if q.state is JobState.RUNNING}
    if first not in running:
        raise AssertionError("a lab with free nodes does not start the first job")
    allocated = {n.node: n.job_id for n in lab.nodes() if n.state is NodeState.ALLOCATED}
    if allocated != {node: q.job_id for q in running.values() for node in q.nodes}:
        raise AssertionError("a lab's nodes and queue disagree on what runs where")

    pending = [q.job_id for q in queued if q.state is JobState.PENDING]
    if not pending:
        raise AssertionError("a lab runs more jobs than its 16 nodes hold")
    lab.cancel(pending[0])
    for what, call in (
        ("a cancel of an ended job", lambda: lab.cancel(pending[0])),
        ("a cancel of an unknown job", lambda: lab.cancel(JobId(99))),
        ("an unknown node's failure", lambda: lab.inject_failure(16)),
        ("an event number below zero", lambda: lab.events(-1)),
    ):
        _refuses(what, call, state, who=who)

    # Two steps and a half into the first job: it has steps to lose, and no checkpoint yet.
    assert isinstance(real, ResolvedTrainingJob) and isinstance(real.proxy, TrainingJob)
    work = real.target_estimate.run.time
    step = convert(work.magnitude, work.unit, Unit.S) / real.proxy.steps
    struck = VirtualTime(2.5 * step)
    lab.run_until(struck)
    _refuses("a past time", lambda: lab.run_until(VirtualTime(struck - 1)), state, who=who)
    victim = running[first].nodes[0]
    lab.inject_failure(victim)
    _refuses("a failure of a node already down", lambda: lab.inject_failure(victim), state, who=who)
    events = lab.events()
    if not any(isinstance(e, NodeFailed) and e.node == victim for e in events) or not any(
        isinstance(e, JobFailed) and e.job_id == first for e in events
    ):
        raise AssertionError("a lab does not fail a running job's node and its job")
    lab.pause()
    if lab.now() != struck:
        raise AssertionError("a lab's clock moves while paused")
    snap = lab.snapshot()
    if (snap.id, snap.t) != (1, struck) or lab.snapshot().id != 2:
        raise AssertionError("a lab does not number its snapshots from 1 at the clock's time")

    lab.run_until(VirtualTime(1e9))  # long past every job's work
    log = _event_log(lab, who)
    if lab.events(5) != log.events[5:]:
        raise AssertionError("a lab does not give its events from a number on")
    if lab.queue():
        raise AssertionError("a lab leaves jobs unfinished long after their work is done")
    ended = {e.job_id: e.state for e in log.ended()}
    if sorted(ended) != [first, second, third, fourth] or ended[pending[0]] is not (
        JobState.CANCELLED
    ):
        raise AssertionError("a lab does not end every job once, a cancelled one cancelled")
    if not any(isinstance(e, JobRestarted) and e.job_id == first for e in log.events):
        raise AssertionError("a lab does not restart a job whose node failed")
    if ended[first] is not JobState.COMPLETED:
        raise AssertionError("a lab does not complete a restarted job")
    if any(ended[j] is not JobState.COMPLETED for j in ended if j not in (first, pending[0])):
        raise AssertionError("a lab does not complete a job nobody cancelled or failed")
    late = lab.submit(
        lab.confirm(_resolved(lab, fixtures.short_host_training_request()), accept_defaults=True)
    )
    if [(q.job_id, q.state) for q in lab.queue()] != [(late, JobState.RUNNING)]:
        raise AssertionError("a lab with free nodes does not start a job")
    held = set(lab.queue()[0].nodes)
    lab.cancel(late)
    if lab.queue() or any(
        n.job_id == late or (n.node in held and n.state is NodeState.ALLOCATED) for n in lab.nodes()
    ):
        raise AssertionError("a lab does not free a cancelled running job's nodes")
    last = [(e.job_id, e.state) for e in _event_log(lab, who).ended()[-1:]]
    if last != [(late, JobState.CANCELLED)]:
        raise AssertionError("a lab does not end a cancelled running job cancelled")
    _check_accounting_against_events(lab, who)
    for record in lab.accounting([first]):
        check_round_trip(record)
    if [r.job_id for r in lab.accounting([third, first])] != [first, third]:
        raise AssertionError("a lab does not give accounting by job ID")
    _refuses("accounting of an unknown job", lambda: lab.accounting([JobId(99)]), state, who=who)
    _check_register_and_promote(lab, real.proxy.model, first, second, late, who)
    _check_register_stopped(lab, who)


def _submit_real_training(lab: LabAPI) -> tuple[JobId, TrainingJob]:
    resolved = _resolved(lab, fixtures.short_training_request())
    proxy = resolved.proxy
    assert isinstance(proxy, TrainingJob)
    return lab.submit(lab.confirm(resolved, accept_defaults=True)), proxy


def _run_to_checkpoint(
    lab: LabAPI, job: JobId, proxy: TrainingJob, name: ModelName, who: str
) -> list[CheckpointRef]:
    """Run ``job`` until its events show a saved checkpoint, still running; give them."""
    actor = "conformance"
    start, step = float(lab.now()), 1.0

    def saved() -> list[CheckpointRef]:
        return [
            e.checkpoint
            for e in lab.events()
            if isinstance(e, JobCheckpointed) and e.job_id == job and e.checkpoint is not None
        ]

    def queued() -> bool:
        return job in {q.job_id for q in lab.queue()}

    for _ in range(64):  # 1 s doubling: past any run's first checkpoint, well before 2**64 s
        if saved():
            break
        if not queued():
            raise AssertionError(f"{who} ends a training run before it saves a checkpoint")
        _refuses(
            "a run that has not ended to register",
            lambda: lab.register(name, proxy.run_id, actor),
            lab.events,
            who=who,
        )
        lab.run_until(VirtualTime(start + step))
        step *= 2
    if not saved():
        raise AssertionError(f"{who} does not run a training run to its first checkpoint")
    if not queued():
        raise AssertionError(f"{who} ends a training run as it saves its first checkpoint")
    return saved()


def _check_register_stopped(lab: LabAPI, who: str) -> None:
    """Cancel a Real training run once it saved a checkpoint, then register it (T59-D3)."""
    job, proxy = _submit_real_training(lab)
    name = ModelName("stopped-model")
    actor = "conformance"
    saved = _run_to_checkpoint(lab, job, proxy, name, who)
    lab.cancel(job)
    ended = _end_of(_event_log(lab, who), job, f"{who} does not end a training run it cancelled")
    if [r.source for r in ended.data] != [proxy.dataset]:
        raise AssertionError(f"{who} ends a stopped training run without the data it read")
    if ended.checkpoint != saved[-1]:
        raise AssertionError(f"{who} ends a stopped training run without its last checkpoint")
    try:
        version = lab.register(name, proxy.run_id, actor)
    except ValueError as error:
        raise AssertionError(f"{who} refuses to register a stopped run: {error}") from error
    if (version.checkpoint, version.lineage.data) != (ended.checkpoint, ended.data):
        raise AssertionError(f"{who} does not register a stopped run at its checkpoint and data")


def _check_real_failure(lab: LabAPI, fail: Callable[[LabAPI, RunId], None], who: str) -> None:
    """Make a Real training run fail on its own after a checkpoint, and follow its story."""
    job, proxy = _submit_real_training(lab)
    name = ModelName("failed-model")
    _run_to_checkpoint(lab, job, proxy, name, who)
    fail(lab, proxy.run_id)

    def story() -> tuple[JobEvent, ...]:
        return _event_log(lab, who).of_job(job)

    def failure() -> int | None:
        return next((i for i, e in enumerate(story()) if isinstance(e, JobFailed)), None)

    def run(until: Callable[[], bool]) -> None:
        start, step = float(lab.now()), 1.0
        for _ in range(64):  # 1 s doubling, as to the checkpoint
            if until():
                return
            lab.run_until(VirtualTime(start + step))
            step *= 2

    run(lambda: failure() is not None or job not in {q.job_id for q in lab.queue()})
    index = failure()
    if index is None:
        raise AssertionError(f"{who} does not record a real job failing on its own")
    run(lambda: len(story()) > index + 1)  # a restart may wait for nodes
    events = story()
    failed = events[index]
    assert isinstance(failed, JobFailed)
    if not isinstance(failed.cause, JobFailure):
        raise AssertionError(f"{who} does not record a real job's own failure as its reason")
    if failed.lost_work.magnitude <= 0:
        raise AssertionError(f"{who} loses no work when a job fails past its checkpoint")
    saved = [e.checkpoint for e in events[:index] if isinstance(e, JobCheckpointed)]
    if not saved:
        raise AssertionError(f"{who} records no checkpoint before a job fails past its checkpoint")
    last = saved[-1]
    after = events[index + 1] if index + 1 < len(events) else None
    if isinstance(after, JobRestarted):
        if after.checkpoint != last:
            raise AssertionError(f"{who} does not restart a failed job from its last checkpoint")
        lab.run_until(VirtualTime(float(lab.now()) + 1e9))
        ended = [e for e in story() if isinstance(e, JobEnded)]
        if [e.state for e in ended] != [JobState.COMPLETED]:
            raise AssertionError(f"{who} does not complete a job restarted after failing")
    elif isinstance(after, JobEnded) and after.state is JobState.FAILED:
        if job in {q.job_id for q in lab.queue()} or any(n.job_id == job for n in lab.nodes()):
            raise AssertionError(f"{who} keeps a job it ended FAILED in its queue or nodes")
        if (after.checkpoint, [r.source for r in after.data]) != (last, [proxy.dataset]):
            raise AssertionError(f"{who} ends a failed run without its last checkpoint and data")
        try:
            version = lab.register(name, proxy.run_id, "conformance")
        except ValueError as error:
            raise AssertionError(f"{who} refuses to register a failed run: {error}") from error
        if (version.checkpoint, version.lineage.data) != (after.checkpoint, after.data):
            raise AssertionError(f"{who} does not register a failed run at its checkpoint and data")
    else:
        raise AssertionError(f"{who} neither restarts a job failing on its own nor ends it FAILED")
    _check_accounting_against_events(lab, who)


def _check_register_and_promote(
    lab: LabAPI, model: ModelSpec, real: JobId, modeled: JobId, cancelled: JobId, who: str
) -> None:
    """Register the Real job's run and promote it, on a lab whose stages have no gates."""
    runs = {r.job_id: r.run_id for r in lab.accounting([real, modeled, cancelled])}
    if set(runs) != {real, modeled, cancelled}:
        raise AssertionError(f"{who} does not give accounting by job ID")
    log = _event_log(lab, who)
    ended = _end_of(log, real, f"{who} does not end a completed training job")
    if ended.checkpoint is None:
        raise AssertionError(f"{who} ends a completed training job with no checkpoint")
    unsaved = CheckpointRef(run_id=runs[real], step=ended.checkpoint.step + 1)
    name = ModelName("conformance-model")
    actor = "conformance"
    for what, call in (
        ("an unknown run to register", lambda: lab.register(name, RunId("run-99"), actor)),
        ("a Modeled run to register", lambda: lab.register(name, runs[modeled], actor)),
        (
            "a run that saved no checkpoint to register",
            lambda: lab.register(name, runs[cancelled], actor),
        ),
        (
            "a checkpoint its run did not save",
            lambda: lab.register(name, runs[real], actor, checkpoint=unsaved),
        ),
        (
            "an unregistered version to promote",
            lambda: lab.promote(ModelVersionRef(name=name, version=1), Stage.STAGING, actor, "go"),
        ),
    ):
        _refuses(what, call, lab.events, who=who)
    version = lab.register(name, runs[real], actor)
    if (version.version, version.stage, version.registered_at) != (1, Stage.CANDIDATE, lab.now()):
        raise AssertionError(f"{who} does not register a run as a new candidate, now")
    lineage = version.lineage
    if (version.checkpoint, lineage.model, lineage.data, lineage.record.run_id) != (
        ended.checkpoint,
        model,
        ended.data,
        runs[real],
    ):
        raise AssertionError(
            f"{who} does not register a run with its model and its end's checkpoint and data"
        )
    if lineage.parent is not None or version.registered_by != actor:
        raise AssertionError(f"{who} does not register a version as asked")
    child = lab.register(name, runs[real], actor, parent=version.ref)
    if (child.version, child.lineage.parent) != (2, version.ref):
        raise AssertionError(f"{who} does not register a version with its parent")
    checkpoints = [
        e.checkpoint
        for e in log.of_job(real)
        if isinstance(e, JobCheckpointed) and e.checkpoint is not None
    ]
    if checkpoints:
        earlier = lab.register(name, runs[real], actor, checkpoint=checkpoints[0])
        if (earlier.version, earlier.checkpoint) != (3, checkpoints[0]):
            raise AssertionError(f"{who} does not register a checkpoint it is asked to")
    staged = _promoted(lab, version.ref, Stage.STAGING, actor, "ready", who)
    _refuses(
        "a promotion to the stage a version is in",
        lambda: lab.promote(version.ref, Stage.STAGING, actor, "again"),
        lab.events,
        who=who,
    )
    shipped = _promoted(lab, version.ref, Stage.PRODUCTION, actor, "ship", who)
    if (staged.id, shipped.id) != (1, 2):
        raise AssertionError(f"{who} does not number promotions from 1")
    _refuses(
        "an unknown promotion to read",
        lambda: lab.promotion(shipped.id + 1),
        lab.events,
        who=who,
    )


def _promoted(
    lab: LabAPI, ref: ModelVersionRef, stage: Stage, actor: str, reason: str, who: str
) -> Promotion:
    """Promote ``ref`` to ``stage``, a stage with no gates, and run the clock until it ends."""
    _refuses(
        "a promotion with a blank reason",
        lambda: lab.promote(ref, stage, actor, " "),
        lab.events,
        who=who,
    )
    started = lab.promote(ref, stage, actor, reason)
    asked = (started.ref, started.stage, started.actor, started.reason, started.override)
    if asked != (ref, stage, actor, reason, False) or started.started != lab.now():
        raise AssertionError(f"{who} does not start a promotion now, as asked")
    if lab.promotion(started.id) != started:
        raise AssertionError(f"{who} does not read a promotion back as it started")
    begin, step = float(lab.now()), 1.0
    for _ in range(64):  # 1 s doubling: past any promotion's end, well before 2**64 s
        promotion = lab.promotion(started.id)
        if promotion.state is not PromotionState.RUNNING:
            break
        for other in Stage:  # to any stage: one promotion of a version at a time
            _refuses(
                "a second promotion of a version while one runs",
                lambda other=other: lab.promote(ref, other, actor, reason),
                lab.events,
                who=who,
            )
        lab.run_until(VirtualTime(begin + step))
        step *= 2
    promotion = lab.promotion(started.id)
    if promotion.state is PromotionState.RUNNING:
        raise AssertionError(f"{who} never ends a promotion")
    if promotion.state is not PromotionState.PROMOTED:
        raise AssertionError(f"{who} refuses a promotion with no gates: {promotion.refusal}")
    if promotion.ended is None or promotion.ended > lab.now():
        raise AssertionError(f"{who} ends a promotion after the clock's time")
    fields = ("id", "ref", "stage", "actor", "reason", "override", "started")
    if any(getattr(promotion, f) != getattr(started, f) for f in fields):
        raise AssertionError(f"{who} does not record a promotion as made")
    # Its version's last change is this move, at its end, on its gates (Promotion's rule).
    if promotion.gates:
        raise AssertionError(f"{who} records gates on a stage that has none")
    return promotion
