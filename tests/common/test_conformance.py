import math
from typing import Any

import pytest
from pydantic import field_serializer

from orrery.common import (
    BatchState,
    Calibration,
    CheckpointCost,
    ClusterSpec,
    Contract,
    FakePerformanceModel,
    FrozenMap,
    MemoryReport,
    ModelSpec,
    ParallelPlan,
    PerformanceModel,
    Placement,
    Precision,
    Provenance,
    RunEstimate,
    ServingIterationCost,
    ServingLayout,
    ServingMemory,
    StepCost,
    Unit,
    Value,
    check_performance_model,
    check_round_trip,
)


class _Ok(Contract):
    name: str
    sizes: tuple[int, ...] = ()
    scale: float = 1.0


def test_a_contract_that_round_trips_passes() -> None:
    check_round_trip(_Ok(name="1e3", sizes=(1, 2), scale=0.5))


def test_a_contract_that_does_not_read_back_equal_fails() -> None:
    with pytest.raises(AssertionError, match="does not read back equal"):
        check_round_trip(_Ok(name="x", scale=math.nan))


_calls = 0


class _Drifting(Contract):
    name: str

    @field_serializer("name")
    def _count(self, name: str) -> str:
        global _calls
        _calls += 1
        return f"{name}{_calls}"

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, _Drifting)

    __hash__ = Contract.__hash__


def test_a_contract_that_writes_different_json_twice_fails() -> None:
    with pytest.raises(AssertionError, match="does not write the same JSON twice"):
        check_round_trip(_Drifting(name="x"))


_comparisons = 0


class _EqualOnce(Contract):
    """Equal to anything the first time it is compared, and to nothing after."""

    name: str

    def __eq__(self, other: Any) -> bool:
        global _comparisons
        _comparisons += 1
        return _comparisons == 1

    __hash__ = Contract.__hash__


def test_a_contract_that_loads_differently_through_load_config_fails() -> None:
    # No real contract is known to load differently, so this one passes the first
    # comparison (the JSON read-back) and fails the second (the load_config one).
    global _comparisons
    _comparisons = 0
    with pytest.raises(AssertionError, match="does not load equal through load_config"):
        check_round_trip(_EqualOnce(name="x"))
    assert _comparisons == 2


def test_a_contract_that_does_not_load_through_load_config_fails() -> None:
    # Infinity reads back from JSON (T7-D14) but is not a YAML 1.2 number.
    with pytest.raises(AssertionError, match="does not load through load_config"):
        check_round_trip(_Ok(name="x", scale=math.inf))


class _Labelled(Contract):
    name: str
    labels: FrozenMap[str]
    inner: _Ok


@pytest.mark.parametrize("char", ["\x85", "\u2028", "\u2029"])
def test_a_contract_holding_a_yaml_1_1_line_break_round_trips(char: str) -> None:
    # PyYAML reads NEL, LS and PS as line breaks, so they must be written escaped.
    text = f"a{char}b"
    check_round_trip(
        _Labelled(name=text, labels=FrozenMap({text: text}), inner=_Ok(name=text, sizes=(1,)))
    )


def _modeled(value: Value, magnitude: float) -> Value:
    return value.model_copy(update={"magnitude": magnitude, "band": None})


class _Shifting(FakePerformanceModel):
    """Every other step it reports a different MFU."""

    def __init__(self) -> None:
        self.calls = 0

    def training_step(
        self,
        model: ModelSpec,
        plan: ParallelPlan,
        cluster: ClusterSpec,
        placement: Placement,
        calibration: Calibration,
    ) -> StepCost:
        step = super().training_step(model, plan, cluster, placement, calibration)
        self.calls += 1
        if self.calls % 2:
            return step
        return step.model_copy(update={"mfu": _modeled(step.mfu, 0.01)})


class _RunEdit(FakePerformanceModel):
    """The fake's run, changed by ``edit``."""

    def edit(self, run: RunEstimate) -> RunEstimate:
        raise NotImplementedError

    def training_run(
        self,
        model: ModelSpec,
        plan: ParallelPlan,
        cluster: ClusterSpec,
        placement: Placement,
        calibration: Calibration,
        tokens: Value,
    ) -> RunEstimate:
        return self.edit(super().training_run(model, plan, cluster, placement, calibration, tokens))


class _OwnStep(_RunEdit):
    def edit(self, run: RunEstimate) -> RunEstimate:
        return run.model_copy(
            update={"step": run.step.model_copy(update={"mfu": _modeled(run.step.mfu, 0.01)})}
        )


class _ExtraStep(_RunEdit):
    def edit(self, run: RunEstimate) -> RunEstimate:
        steps = run.steps + 1
        return RunEstimate(
            step=run.step,
            steps=steps,
            time=_modeled(run.time, steps * run.step.total.magnitude),
            accelerator_time=run.accelerator_time,
            flop=run.flop,
            throughput=run.throughput,
        )


class _CheapHours(_RunEdit):
    def edit(self, run: RunEstimate) -> RunEstimate:
        hours = _modeled(run.accelerator_time, run.accelerator_time.magnitude / 2)
        return run.model_copy(update={"accelerator_time": hours})


class _Unsettled(_RunEdit):
    """Every other run reports a different throughput."""

    def __init__(self) -> None:
        self.calls = 0

    def edit(self, run: RunEstimate) -> RunEstimate:
        self.calls += 1
        if self.calls % 2:
            return run
        throughput = _modeled(run.throughput, run.throughput.magnitude / 2)
        return run.model_copy(update={"throughput": throughput})


class _Measured(FakePerformanceModel):
    """Its steps are labelled Measured, built without validation."""

    def training_step(
        self,
        model: ModelSpec,
        plan: ParallelPlan,
        cluster: ClusterSpec,
        placement: Placement,
        calibration: Calibration,
    ) -> StepCost:
        step = super().training_step(model, plan, cluster, placement, calibration)
        measured = step.total.model_copy(update={"provenance": Provenance.MEASURED})
        return StepCost.model_construct(
            compute=step.compute,
            communication=step.communication,
            bubble=step.bubble,
            optimizer=step.optimizer,
            total=measured,
            mfu=step.mfu,
        )


class _MemoryEdit(FakePerformanceModel):
    """The fake's memory report, changed by ``edit``."""

    def edit(self, report: MemoryReport) -> MemoryReport:
        raise NotImplementedError

    def memory(self, model: ModelSpec, plan: ParallelPlan, cluster: ClusterSpec) -> MemoryReport:
        return self.edit(super().memory(model, plan, cluster))


class _OneStage(_MemoryEdit):
    def edit(self, report: MemoryReport) -> MemoryReport:
        return MemoryReport(stages=report.stages[:1], capacity=report.capacity)


class _Roomy(_MemoryEdit):
    def edit(self, report: MemoryReport) -> MemoryReport:
        return report.model_copy(update={"capacity": _modeled(report.capacity, 1e15)})


class _UnsettledMemory(_MemoryEdit):
    def __init__(self) -> None:
        self.calls = 0

    def edit(self, report: MemoryReport) -> MemoryReport:
        self.calls += 1
        if self.calls % 2:
            return report
        return report.model_copy(update={"capacity": _modeled(report.capacity, 1.0)})


class _FastStorage(FakePerformanceModel):
    """Saves a checkpoint (or with ``load``, loads it) in half the time bandwidth allows."""

    def __init__(self, part: str = "save") -> None:
        self.part = part

    def checkpoint(
        self, model: ModelSpec, plan: ParallelPlan, cluster: ClusterSpec
    ) -> CheckpointCost:
        cost = super().checkpoint(model, plan, cluster)
        time = getattr(cost, self.part)
        return cost.model_copy(update={self.part: _modeled(time, time.magnitude / 2)})


class _UnsettledCheckpoint(FakePerformanceModel):
    def __init__(self) -> None:
        self.calls = 0

    def checkpoint(
        self, model: ModelSpec, plan: ParallelPlan, cluster: ClusterSpec
    ) -> CheckpointCost:
        self.calls += 1
        cost = super().checkpoint(model, plan, cluster)
        if self.calls % 2:
            return cost
        return cost.model_copy(update={"load": _modeled(cost.load, cost.load.magnitude * 2)})


class _ServingEdit(FakePerformanceModel):
    """The fake's serving cost, scaled by ``factor(batch)``."""

    def factor(self, batch: BatchState) -> float:
        raise NotImplementedError

    def serving_iteration(
        self,
        model: ModelSpec,
        batch: BatchState,
        layout: ServingLayout,
        cluster: ClusterSpec,
        calibration: Calibration,
    ) -> ServingIterationCost:
        cost = super().serving_iteration(model, batch, layout, cluster, calibration)
        k = self.factor(batch)
        return ServingIterationCost(
            compute=_modeled(cost.compute, cost.compute.magnitude * k),
            communication=_modeled(cost.communication, cost.communication.magnitude * k),
            total=_modeled(cost.total, cost.total.magnitude * k),
        )


class _CacheSpeedsUp(_ServingEdit):
    def factor(self, batch: BatchState) -> float:
        return 0.1 if batch.cached_tokens > 16 * 2048 else 1.0


class _PrefillSpeedsUp(_ServingEdit):
    def factor(self, batch: BatchState) -> float:
        return 0.01 if batch.new_tokens > 16 else 1.0


class _UnsettledServing(_ServingEdit):
    def __init__(self) -> None:
        self.calls = 0

    def factor(self, batch: BatchState) -> float:
        self.calls += 1
        return 1.0 + self.calls % 2


class _ServingMemoryEdit(FakePerformanceModel):
    """The fake's serving memory, changed by ``edit``."""

    def edit(self, memory: ServingMemory, layout: ServingLayout) -> ServingMemory:
        raise NotImplementedError

    def serving_memory(
        self, model: ModelSpec, layout: ServingLayout, cluster: ClusterSpec
    ) -> ServingMemory:
        return self.edit(super().serving_memory(model, layout, cluster), layout)


class _RoomyServing(_ServingMemoryEdit):
    def edit(self, memory: ServingMemory, layout: ServingLayout) -> ServingMemory:
        return memory.model_copy(update={"capacity": _modeled(memory.capacity, 1e15)})


class _AssumedServingMemory(_ServingMemoryEdit):
    """Its KV tokens are labelled Assumed, built without validation."""

    def edit(self, memory: ServingMemory, layout: ServingLayout) -> ServingMemory:
        assumed = memory.kv_tokens.model_copy(update={"provenance": Provenance.ASSUMED})
        return ServingMemory.model_construct(
            weights=memory.weights,
            kv_cache_per_token=memory.kv_cache_per_token,
            capacity=memory.capacity,
            kv_tokens=assumed,
        )


class _UnsettledServingMemory(_ServingMemoryEdit):
    def __init__(self) -> None:
        self.calls = 0

    def edit(self, memory: ServingMemory, layout: ServingLayout) -> ServingMemory:
        self.calls += 1
        if self.calls % 2:
            return memory
        return memory.model_copy(update={"kv_tokens": _modeled(memory.kv_tokens, 0.0)})


class _FewerTokens(_ServingMemoryEdit):
    """Holds no KV tokens when ``layout`` has ``field`` at ``value``."""

    def __init__(self, field: str, value: object) -> None:
        self.field = field
        self.value = value

    def edit(self, memory: ServingMemory, layout: ServingLayout) -> ServingMemory:
        if getattr(layout, self.field) != self.value:
            return memory
        return memory.model_copy(update={"kv_tokens": _modeled(memory.kv_tokens, 0.0)})


class _Flat(FakePerformanceModel):
    """Every run is one step, however many tokens."""

    def training_run(
        self,
        model: ModelSpec,
        plan: ParallelPlan,
        cluster: ClusterSpec,
        placement: Placement,
        calibration: Calibration,
        tokens: Value,
    ) -> RunEstimate:
        one = Value(magnitude=1.0, unit=Unit.TOKENS, provenance=Provenance.ASSUMED)
        return super().training_run(model, plan, cluster, placement, calibration, one)


@pytest.mark.parametrize(
    ("model", "problem"),
    [
        (_Shifting(), "different costs for equal inputs"),
        (_Unsettled(), "different estimates for equal inputs"),
        (_Measured(), "StepCost does not read back from its JSON"),
        (_OwnStep(), "does not build on training_step"),
        (_ExtraStep(), "steps of"),
        (_CheapHours(), "not its time times"),
        (_Flat(), "steps of"),
        (_OneStage(), "has 1 stages, not the plan's 4"),
        (_Roomy(), "more than the accelerator's memory"),
        (_UnsettledMemory(), "different reports for equal inputs"),
        (_FastStorage("save"), "saved faster than the storage's bandwidth allows"),
        (_FastStorage("load"), "loaded faster than the storage's bandwidth allows"),
        (_UnsettledCheckpoint(), "different costs for equal inputs"),
        (_CacheSpeedsUp(), "more cached tokens is faster"),
        (_PrefillSpeedsUp(), "more new tokens is faster"),
        (_UnsettledServing(), "serving_iteration gives different costs"),
        (_RoomyServing(), "serving memory offers more than the accelerator's memory"),
        (_UnsettledServingMemory(), "serving_memory gives different reports"),
        (_AssumedServingMemory(), "ServingMemory does not read back from its JSON"),
        (
            _FewerTokens("kv_cache_precision", Precision.FP8),
            "an FP8 KV cache holds fewer tokens than a BF16 one",
        ),
        (_FewerTokens("tensor_parallel_size", 8), "TP 8 holds fewer KV tokens than TP 4"),
    ],
)
def test_a_performance_model_that_breaks_its_contract_fails_conformance(
    model: PerformanceModel, problem: str
) -> None:
    with pytest.raises(AssertionError, match=problem):
        check_performance_model(model)


def test_the_fake_performance_model_passes_conformance() -> None:
    check_performance_model(FakePerformanceModel())


def test_a_contract_built_without_validation_that_its_type_refuses_fails() -> None:
    outside = Value.model_construct(
        magnitude=1.0, unit=Unit.S, provenance=Provenance.MODELED, band=(2.0, 3.0)
    )
    with pytest.raises(AssertionError, match="Value does not read back from its JSON"):
        check_round_trip(outside)
