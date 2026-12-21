from typing import Any

import pytest
from pydantic import ValidationError

from orrery.common import (
    FakePerformanceModel,
    MemoryReport,
    ParallelPlan,
    Provenance,
    Recompute,
    StageMemory,
    Unit,
    Value,
    check_round_trip,
    fixtures,
)

_FAKE = FakePerformanceModel()
_PARTS = ("parameters", "gradients", "optimizer_state", "activations", "workspace")


def _v(
    magnitude: float, unit: Unit = Unit.GIB, provenance: Provenance = Provenance.MODELED
) -> Value:
    return Value(magnitude=magnitude, unit=unit, provenance=provenance)


def _stage(number: int = 0, /, **fields: Value) -> StageMemory:
    base = {name: _v(2.0) for name in _PARTS} | {"total": _v(10.0)}
    return StageMemory(stage=number, **{**base, **fields})


def _report(*totals: float, capacity: float = 76.0) -> MemoryReport:
    stages = tuple(_stage(i, activations=_v(t - 8.0), total=_v(t)) for i, t in enumerate(totals))
    return MemoryReport(stages=stages, capacity=_v(capacity))


def test_a_stage_is_its_parts_and_their_total() -> None:
    stage = _stage()
    assert len(stage.parts) == 5
    check_round_trip(stage)


def test_a_stage_total_must_be_the_sum_of_its_parts() -> None:
    with pytest.raises(ValidationError, match="stage 0 memory total 11 GiB is not the sum"):
        _stage(total=_v(11.0))


@pytest.mark.parametrize("part", [*_PARTS, "total"])
def test_stage_memory_is_modeled_data(part: str) -> None:
    current = getattr(_stage(), part)
    with pytest.raises(ValidationError, match="must be modeled, not assumed"):
        _stage(**{part: _v(current.magnitude, provenance=Provenance.ASSUMED)})
    with pytest.raises(ValidationError, match="must measure data"):
        _stage(**{part: _v(current.magnitude, Unit.S)})


def test_a_stage_part_may_be_zero_and_its_parts_in_other_units() -> None:
    stage = _stage(gradients=_v(0.0), activations=_v(4 * 1024.0, Unit.MIB))
    assert stage.gradients.magnitude == 0.0


def test_a_report_numbers_its_stages_from_zero_in_order() -> None:
    check_round_trip(_report(50.0, 40.0))
    for numbers in [(1,), (0, 2), (1, 0), (0, 0)]:
        with pytest.raises(ValidationError, match="numbered 0 to"):
            MemoryReport(stages=tuple(_stage(n) for n in numbers), capacity=_v(76.0))
    with pytest.raises(ValidationError, match="stages"):
        MemoryReport(stages=(), capacity=_v(76.0))


@pytest.mark.parametrize(
    ("capacity", "problem"),
    [
        (_v(0.0), "capacity must be positive"),
        (_v(76.0, provenance=Provenance.ASSUMED), "capacity must be modeled"),
        (_v(76.0, Unit.GB_PER_S), "capacity must measure data"),
    ],
)
def test_capacity_is_modeled_positive_data(capacity: Value, problem: str) -> None:
    with pytest.raises(ValidationError, match=problem):
        MemoryReport(stages=(_stage(),), capacity=capacity)


def test_the_peak_stage_needs_the_most_memory() -> None:
    assert _report(50.0, 70.0, 60.0).peak.stage == 1
    assert _report(70.0, 70.0).peak.stage == 0
    smaller_in_mib = _stage(1, activations=_v(1024.0, Unit.MIB), total=_v(9 * 1024.0, Unit.MIB))
    mixed = MemoryReport(stages=(_stage(0), smaller_in_mib), capacity=_v(76.0))
    assert mixed.peak.stage == 0


@pytest.mark.parametrize(
    ("totals", "capacity", "fits"),
    [((50.0, 76.0), 76.0, True), ((50.0, 76.5), 76.0, False), ((10.0,), 10.0 / 1024, False)],
)
def test_a_plan_fits_when_every_stage_is_within_capacity(
    totals: tuple[float, ...], capacity: float, fits: bool
) -> None:
    assert _report(*totals, capacity=capacity).fits is fits


def test_the_capacity_unit_does_not_change_whether_a_plan_fits() -> None:
    assert MemoryReport(stages=(_stage(),), capacity=_v(10.0 * 2**30, Unit.B)).fits
    assert not MemoryReport(stages=(_stage(),), capacity=_v(9.5 * 1024, Unit.MIB)).fits


# The fake's memory model.


def _memory(plan: ParallelPlan, model: Any = None) -> MemoryReport:
    preset = fixtures.large_dense_preset()
    return _FAKE.memory(model or preset.model, plan, preset.cluster)


def _plan(**fields: Any) -> ParallelPlan:
    return fixtures.large_dense_preset().plan.model_copy(update=fields)


def test_the_large_dense_preset_fits_its_cluster() -> None:
    report = fixtures.large_dense_memory_report()
    assert report.fits
    assert len(report.stages) == 4
    assert report.capacity.magnitude == pytest.approx(0.95 * 80 * 2**30)
    assert report.capacity.band is None


def test_a_large_model_on_one_node_without_sharding_does_not_fit() -> None:
    plan = ParallelPlan(
        tensor_model_parallel_size=8, micro_batch_size=1, global_batch_size=8, seq_length=8192
    )
    report = _FAKE.memory(fixtures.large_dense_model(), plan, fixtures.one_node_cluster())
    assert not report.fits
    assert len(report.stages) == 1


def test_the_end_stages_hold_the_embedding_and_the_head() -> None:
    stages = fixtures.large_dense_memory_report().stages
    assert stages[0].parameters.magnitude > stages[1].parameters.magnitude
    assert stages[3].parameters.magnitude == pytest.approx(stages[0].parameters.magnitude)
    assert stages[1].parameters.magnitude == pytest.approx(stages[2].parameters.magnitude)


def test_earlier_stages_hold_more_micro_batches_in_flight() -> None:
    activations = [s.activations.magnitude for s in fixtures.large_dense_memory_report().stages]
    assert activations == pytest.approx(
        [4 * activations[3], 3 * activations[3], 2 * activations[3], activations[3]]
    )


def test_zero_stages_shard_optimizer_state_then_gradients_then_parameters() -> None:
    by_stage = [_memory(_plan(zero_stage=z)).stages[1] for z in range(4)]
    dp = 4
    assert by_stage[1].optimizer_state.magnitude == pytest.approx(
        by_stage[0].optimizer_state.magnitude / dp
    )
    assert by_stage[1].gradients.magnitude == pytest.approx(by_stage[0].gradients.magnitude)
    assert by_stage[2].gradients.magnitude == pytest.approx(by_stage[0].gradients.magnitude / dp)
    assert by_stage[2].parameters.magnitude == pytest.approx(by_stage[0].parameters.magnitude)
    assert by_stage[3].parameters.magnitude == pytest.approx(by_stage[0].parameters.magnitude / dp)


def test_full_recomputation_trades_activations_away() -> None:
    kept = [
        _memory(_plan(recompute_granularity=r)).stages[0].activations.magnitude
        for r in (None, Recompute.SELECTIVE, Recompute.FULL)
    ]
    # Fused attention keeps no attention scores, which is all selective recomputation drops.
    assert kept[0] == kept[1]
    assert kept[2] == pytest.approx(kept[0] * 2 / 34)


def test_full_recomputation_keeps_each_layer_input_whole_on_every_rank_without_sp() -> None:
    def kept(sp: bool) -> float:
        plan = _plan(recompute_granularity=Recompute.FULL, sequence_parallel=sp)
        return _memory(plan).stages[0].activations.magnitude

    assert kept(False) == pytest.approx(8 * kept(True))  # the preset's 8 TP ranks


def test_sequence_parallelism_splits_every_activation_over_tensor_parallel_ranks() -> None:
    split = _memory(_plan(sequence_parallel=True)).stages[0].activations.magnitude
    unsplit = _memory(_plan(sequence_parallel=False)).stages[0].activations.magnitude
    # 10 of 34 bytes per token per hidden unit stay whole on every TP rank without SP.
    assert unsplit == pytest.approx(split * (10 + 24 / 8) / (34 / 8))


def test_expert_parallelism_splits_only_the_experts() -> None:
    def params(ep: int) -> float:
        plan = ParallelPlan(
            tensor_model_parallel_size=2,
            expert_model_parallel_size=ep,
            data_parallel_size=8,
            micro_batch_size=1,
            global_batch_size=8,
            seq_length=4096,
        )
        report = _FAKE.memory(fixtures.moe_model(), plan, fixtures.multi_rack_cluster())
        return report.stages[0].parameters.magnitude

    assert params(1) / 8 < params(8) < params(1)


def test_the_workspace_is_a_share_of_the_rest() -> None:
    for stage in fixtures.large_dense_memory_report().stages:
        rest = sum(v.magnitude for v in stage.parts[:4])
        assert stage.workspace.magnitude == pytest.approx(0.05 * rest)


def test_zero_shards_experts_only_over_the_ranks_that_share_them() -> None:
    def optimizer_state(zero: int) -> float:
        plan = ParallelPlan(
            expert_model_parallel_size=8,
            data_parallel_size=8,
            zero_stage=zero,
            micro_batch_size=1,
            global_batch_size=8,
            seq_length=4096,
        )
        report = _FAKE.memory(fixtures.moe_model(), plan, fixtures.one_node_cluster())
        return report.stages[0].optimizer_state.magnitude

    # EP 8 over DP 8 leaves each expert on one rank: ZeRO can shard only the dense part,
    # a small share of a mixture-of-experts model, so far less than an 8-way cut.
    assert 0.5 * optimizer_state(0) < optimizer_state(1) < optimizer_state(0)


def test_context_parallelism_splits_activations() -> None:
    whole = _memory(_plan()).stages[0].activations.magnitude
    assert _memory(_plan(context_parallel_size=2)).stages[0].activations.magnitude == (
        pytest.approx(whole / 2)
    )


def test_zero_shards_over_data_and_context_parallel_ranks() -> None:
    plain = _memory(_plan(zero_stage=1)).stages[1].optimizer_state.magnitude
    with_cp = _memory(_plan(zero_stage=1, context_parallel_size=2)).stages[1]
    assert with_cp.optimizer_state.magnitude == pytest.approx(plain / 2)


def test_a_stage_holds_no_more_micro_batches_than_a_step_has() -> None:
    one_each = _plan(global_batch_size=4)  # micro batch 1 x DP 4: one micro-batch a step
    activations = {s.activations.magnitude for s in _memory(one_each).stages}
    assert len(activations) == 1


def test_tensor_parallelism_splits_every_parameter() -> None:
    def parameters(model: Any, tp: int) -> list[float]:
        plan = ParallelPlan(
            tensor_model_parallel_size=tp,
            pipeline_model_parallel_size=2,
            data_parallel_size=2,
            micro_batch_size=1,
            global_batch_size=2,
            seq_length=4096,
        )
        return [s.parameters.magnitude for s in _memory(plan, model).stages]

    for model in (fixtures.large_dense_model(), fixtures.moe_model()):
        assert parameters(model, 2) == pytest.approx([p / 2 for p in parameters(model, 1)])


def test_layers_must_split_evenly_over_the_stages() -> None:
    with pytest.raises(ValueError, match="80 layers do not split evenly over 3 stages"):
        _memory(_plan(pipeline_model_parallel_size=3, data_parallel_size=1, global_batch_size=3))


def test_held_state_is_exact_and_activations_carry_the_fakes_band() -> None:
    for stage in fixtures.large_dense_memory_report().stages:
        assert stage.parameters.band is None
        assert stage.gradients.band is None
        assert stage.optimizer_state.band is None
        assert stage.activations.band is not None
