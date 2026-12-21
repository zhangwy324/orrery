"""Checks every producer of a contract runs on what it produces (ROADMAP R2)."""

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from orrery.common.contracts import fixtures
from orrery.common.contracts.cost import SUM_TOLERANCE, PerformanceModel, ServingIterationCost
from orrery.common.contracts.hardware import ClusterSpec, Placement
from orrery.common.contracts.host import Calibration
from orrery.common.contracts.workload import BatchState, ModelSpec, ParallelPlan, SequenceState
from orrery.common.core import (
    ConfigError,
    Contract,
    Provenance,
    Unit,
    Value,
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
    iteration with more cached or more new tokens cannot be faster. The fake passes it;
    box 2 must too (T9-D13).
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
