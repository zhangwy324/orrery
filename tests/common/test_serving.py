import pytest
from pydantic import ValidationError

from orrery.common import (
    BatchState,
    FakePerformanceModel,
    FrozenMap,
    HuggingFaceModel,
    PeakCompute,
    Precision,
    Provenance,
    SequenceState,
    ServingIterationCost,
    ServingLayout,
    Unit,
    Value,
    check_round_trip,
    fixtures,
    freeze_json,
)

_FAKE = FakePerformanceModel()


def _v(
    magnitude: float, unit: Unit = Unit.MS, provenance: Provenance = Provenance.MODELED
) -> Value:
    return Value(magnitude=magnitude, unit=unit, provenance=provenance)


# The serving inputs.


def test_a_replica_uses_tensor_times_pipeline_parallel_accelerators() -> None:
    layout = ServingLayout(tensor_parallel_size=4, pipeline_parallel_size=2)
    assert layout.accelerators == 8
    check_round_trip(layout)
    assert ServingLayout().accelerators == 1


def test_expert_parallelism_must_divide_tensor_parallelism() -> None:
    assert ServingLayout(tensor_parallel_size=8, expert_parallel_size=4).expert_parallel_size == 4
    with pytest.raises(ValidationError, match="expert parallel size 3 does not divide"):
        ServingLayout(tensor_parallel_size=8, expert_parallel_size=3)
    with pytest.raises(ValidationError, match="expert parallel size 2 does not divide"):
        ServingLayout(expert_parallel_size=2)


@pytest.mark.parametrize("field", ["weight_precision", "kv_cache_precision"])
def test_tf32_is_not_a_storage_precision(field: str) -> None:
    with pytest.raises(ValidationError, match="tf32, a compute format"):
        ServingLayout.model_validate({field: Precision.TF32})
    assert getattr(ServingLayout.model_validate({field: Precision.FP8}), field) is Precision.FP8


@pytest.mark.parametrize(
    "field", ["tensor_parallel_size", "pipeline_parallel_size", "expert_parallel_size"]
)
def test_a_layout_size_is_a_positive_integer(field: str) -> None:
    for bad in (0, 1.5, "2"):
        with pytest.raises(ValidationError):
            ServingLayout.model_validate({field: bad})
    assert getattr(ServingLayout.model_validate({field: 1}), field) == 1


def test_a_sequence_computes_at_least_one_new_token() -> None:
    assert SequenceState(new_tokens=1).cached_tokens == 0
    with pytest.raises(ValidationError):
        SequenceState(new_tokens=0)
    with pytest.raises(ValidationError):
        SequenceState(new_tokens=1, cached_tokens=-1)


def test_a_batch_counts_its_sequences_tokens() -> None:
    batch = BatchState(
        sequences=(
            SequenceState(new_tokens=512),
            SequenceState(new_tokens=1, cached_tokens=100),
            SequenceState(new_tokens=1, cached_tokens=900),
        )
    )
    assert batch.new_tokens == 514
    assert batch.cached_tokens == 1000
    check_round_trip(batch)
    with pytest.raises(ValidationError):
        BatchState(sequences=())


# The cost contract.


def test_an_iteration_cost_is_its_parts_and_their_total() -> None:
    cost = ServingIterationCost(compute=_v(10.0), communication=_v(0.0), total=_v(10.0))
    assert cost.parts == (cost.compute, cost.communication)
    check_round_trip(cost)
    check_round_trip(fixtures.large_dense_serving_iteration_cost())


def test_an_iteration_total_must_be_the_sum_of_its_parts() -> None:
    with pytest.raises(ValidationError, match="serving iteration total 11 ms is not the sum"):
        ServingIterationCost(compute=_v(10.0), communication=_v(0.5), total=_v(11.0))
    mixed = ServingIterationCost(compute=_v(0.01, Unit.S), communication=_v(1.0), total=_v(11.0))
    assert mixed.total.magnitude == 11.0


@pytest.mark.parametrize(
    ("field", "value", "problem"),
    [
        ("compute", _v(10.0, provenance=Provenance.ASSUMED), "serving compute must be modeled"),
        ("compute", _v(-1.0), "serving compute must be non-negative"),
        ("communication", _v(1.0, Unit.B), "serving communication must measure time"),
        ("total", _v(0.0), "serving total must be positive"),
    ],
)
def test_iteration_costs_are_modeled_times(field: str, value: Value, problem: str) -> None:
    fields = {"compute": _v(10.0), "communication": _v(0.0), "total": _v(10.0)}
    with pytest.raises(ValidationError, match=problem):
        ServingIterationCost(**(fields | {field: value}))


# The fake's serving model.


def _serve(
    cached: int = 2048,
    new: int = 1,
    sequences: int = 64,
    layout: ServingLayout | None = None,
) -> ServingIterationCost:
    preset = fixtures.large_dense_preset()
    batch = BatchState(
        sequences=tuple(
            SequenceState(new_tokens=new, cached_tokens=cached) for _ in range(sequences)
        )
    )
    return _FAKE.serving_iteration(
        preset.model,
        batch,
        layout or fixtures.large_dense_serving_layout(),
        preset.cluster,
        fixtures.h100_calibration(),
    )


def _formula(cost: ServingIterationCost) -> str:
    assert cost.compute.derivation is not None
    return cost.compute.derivation.formula


def test_an_iteration_as_math_bound_as_memory_bound_is_called_math_bound() -> None:
    tiny, cluster = fixtures.tiny_dense_model(), fixtures.one_node_cluster()
    args = (fixtures.decode_batch_state(), ServingLayout(), cluster, fixtures.h100_calibration())
    derivation = _FAKE.serving_iteration(tiny, *args).compute.derivation
    assert derivation is not None
    flop, moved = derivation.inputs["flop"], derivation.inputs["bytes"]
    # An accelerator whose BF16 peak is the iteration's FLOP a second and whose bandwidth
    # is its bytes a second: both bounds take exactly 1 / FAKE_EFFICIENCY seconds.
    node = cluster.node
    accelerator = node.accelerator.model_copy(
        update={
            "memory_bandwidth": _v(moved.to(Unit.B).magnitude, Unit.B_PER_S, Provenance.ASSUMED),
            "peak_compute": (
                PeakCompute(
                    precision=Precision.BF16,
                    rate=_v(flop.to(Unit.FLOP).magnitude, Unit.FLOP_PER_S, Provenance.ASSUMED),
                ),
            ),
        }
    )
    tied = cluster.model_copy(update={"node": node.model_copy(update={"accelerator": accelerator})})
    cost = _FAKE.serving_iteration(tiny, *args[:2], tied, args[3])
    assert cost.compute.to(Unit.S).magnitude == 2.0
    assert _formula(cost).endswith("math-bound")


def test_more_cached_tokens_make_a_slower_decode() -> None:
    times = [_serve(cached=c).total.magnitude for c in (0, 2048, 8192, 32768)]
    assert times == sorted(times)
    assert len(set(times)) == 4


def test_a_decode_is_memory_bound_and_a_long_prefill_math_bound() -> None:
    assert _formula(_serve()).endswith("memory-bound")
    assert _formula(_serve(cached=0, new=4096, sequences=1)).endswith("math-bound")


@pytest.mark.parametrize(
    ("kv_precision", "kv_bytes"), [(Precision.FP8, 1), (Precision.BF16, 2), (Precision.FP32, 4)]
)
def test_a_decode_reads_every_weight_and_the_kv_cache(
    kv_precision: Precision, kv_bytes: int
) -> None:
    layout = fixtures.large_dense_serving_layout().model_copy(
        update={"kv_cache_precision": kv_precision}
    )
    cost = _serve(cached=2048, sequences=64, layout=layout)
    params = 70_552_387_584  # the large dense preset's parameters
    kv = 2 * 80 * 1024 * (2048 + 1) * 64 * kv_bytes  # K and V, 80 layers, 8 KV heads of 128
    bandwidth = 3.35e12 * 8 * 0.5  # eight H100s at the fake's efficiency
    assert cost.compute.to(Unit.S).magnitude == pytest.approx(
        (2 * params + kv) / bandwidth, rel=1e-9
    )


def test_a_long_prefill_runs_at_the_fakes_share_of_peak() -> None:
    cost = _serve(cached=0, new=4096, sequences=1)
    params = 70_552_387_584
    attention = 4 * 80 * 8192 * 4096 * (4096 + 1) / 2
    flop = 2 * params * 4096 + attention
    assert cost.compute.to(Unit.S).magnitude == pytest.approx(flop / (8 * 0.5 * 989.5e12), rel=1e-9)


def test_tensor_parallelism_splits_an_iteration() -> None:
    four = _serve(layout=ServingLayout(tensor_parallel_size=4)).compute.magnitude
    eight = _serve(layout=ServingLayout(tensor_parallel_size=8)).compute.magnitude
    assert four > eight


def test_pipeline_stages_do_not_shorten_an_iteration() -> None:
    one = _serve(layout=ServingLayout(tensor_parallel_size=4)).compute.magnitude
    two = _serve(
        layout=ServingLayout(tensor_parallel_size=4, pipeline_parallel_size=2)
    ).compute.magnitude
    assert two == pytest.approx(one)


def test_a_smaller_kv_cache_precision_speeds_a_long_context_decode() -> None:
    def time(kv: Precision) -> float:
        layout = ServingLayout(tensor_parallel_size=8, kv_cache_precision=kv)
        return _serve(cached=32768, layout=layout).compute.magnitude

    assert time(Precision.FP8) < time(Precision.BF16) < time(Precision.FP32)


def test_fp8_weights_compute_at_the_fp8_peak() -> None:
    def time(weights: Precision) -> float:
        layout = ServingLayout(tensor_parallel_size=8, weight_precision=weights)
        return _serve(cached=0, new=8192, sequences=1, layout=layout).compute.magnitude

    assert time(Precision.FP8) == pytest.approx(time(Precision.BF16) / 2, rel=1e-2)


def test_integer_weights_halve_reads_but_compute_at_bf16() -> None:
    def cost(weights: Precision, new: int) -> float:
        layout = ServingLayout(tensor_parallel_size=8, weight_precision=weights)
        return _serve(cached=0, new=new, sequences=1, layout=layout).compute.magnitude

    assert cost(Precision.INT8, new=1) == pytest.approx(cost(Precision.BF16, new=1) / 2, rel=1e-2)
    assert cost(Precision.INT8, new=8192) == pytest.approx(cost(Precision.BF16, new=8192))


def test_weights_without_a_peak_of_their_own_compute_at_bf16() -> None:
    def cost(weights: Precision, new: int) -> float:
        layout = ServingLayout(tensor_parallel_size=8, weight_precision=weights)
        return _serve(cached=0, new=new, sequences=1, layout=layout).compute.magnitude

    # The H100 has no FP4 peak: FP4 weights read half FP8's bytes, and compute at BF16.
    assert cost(Precision.FP4, new=1) == pytest.approx(cost(Precision.FP8, new=1) / 2, rel=1e-2)
    assert cost(Precision.FP4, new=8192) == pytest.approx(cost(Precision.BF16, new=8192))
    assert cost(Precision.INT4, new=1) == pytest.approx(cost(Precision.FP4, new=1))


def test_fp16_weights_are_read_as_bf16_ones_are() -> None:
    def cost(weights: Precision) -> float:
        layout = ServingLayout(tensor_parallel_size=8, weight_precision=weights)
        return _serve(layout=layout).compute.magnitude

    assert cost(Precision.FP16) == pytest.approx(cost(Precision.BF16))
    assert cost(Precision.FP32) > cost(Precision.BF16)


def test_a_layout_may_use_every_accelerator_of_the_cluster() -> None:
    cluster = fixtures.one_node_cluster()
    for layout in (
        ServingLayout(tensor_parallel_size=8),
        ServingLayout(tensor_parallel_size=4, pipeline_parallel_size=2),
    ):
        cost = _FAKE.serving_iteration(
            fixtures.tiny_dense_model(),
            fixtures.decode_batch_state(),
            layout,
            cluster,
            fixtures.h100_calibration(),
        )
        assert cost.total.magnitude > 0
    with pytest.raises(ValueError, match="needs 16 accelerators, the cluster has 8"):
        _FAKE.serving_iteration(
            fixtures.tiny_dense_model(),
            fixtures.decode_batch_state(),
            ServingLayout(tensor_parallel_size=8, pipeline_parallel_size=2),
            cluster,
            fixtures.h100_calibration(),
        )


def test_layouts_that_cannot_run_are_refused() -> None:
    with pytest.raises(ValueError, match="needs 1024 accelerators, the cluster has 128"):
        _serve(layout=ServingLayout(tensor_parallel_size=8, pipeline_parallel_size=128))
    with pytest.raises(ValueError, match="expert parallelism needs a mixture-of-experts model"):
        _serve(layout=ServingLayout(tensor_parallel_size=8, expert_parallel_size=2))
    with pytest.raises(ValueError, match="more than H100-SXM5's usable memory"):
        _serve(layout=ServingLayout())


def test_weights_must_fit_the_memory_left_after_the_runtimes_reserve() -> None:
    preset = fixtures.large_dense_preset()
    config = preset.model.config
    assert isinstance(config, FrozenMap)
    deeper = HuggingFaceModel(config=freeze_json({**config, "num_hidden_layers": 95}))
    one_fp8 = ServingLayout(weight_precision=Precision.FP8)
    args = (fixtures.decode_batch_state(), one_fp8, preset.cluster, fixtures.h100_calibration())
    _FAKE.serving_iteration(preset.model, *args)  # 65.7 GiB of FP8 weights fit
    # 95 layers take 77.7 GiB: within the H100's 80 GiB, not the 76 GiB it leaves usable.
    with pytest.raises(ValueError, match=r"77\.7 GiB an accelerator"):
        _FAKE.serving_iteration(deeper, *args)


def test_each_parallel_dimension_adds_a_share_of_compute_in_communication() -> None:
    alone = _serve(layout=ServingLayout(weight_precision=Precision.FP8))
    assert alone.communication.magnitude == 0
    tp = _serve(layout=ServingLayout(tensor_parallel_size=8))
    assert tp.communication.magnitude == pytest.approx(0.05 * tp.compute.magnitude)
    both = _serve(layout=ServingLayout(tensor_parallel_size=4, pipeline_parallel_size=2))
    assert both.communication.magnitude == pytest.approx(0.1 * both.compute.magnitude)
    preset = fixtures.large_dense_preset()
    experts = _FAKE.serving_iteration(
        fixtures.moe_model(),
        fixtures.decode_batch_state(),
        ServingLayout(tensor_parallel_size=8, expert_parallel_size=8),
        preset.cluster,
        fixtures.h100_calibration(),
    )
    assert experts.communication.magnitude == pytest.approx(0.1 * experts.compute.magnitude)


def test_iteration_times_carry_the_fakes_band_and_their_inputs() -> None:
    cost = fixtures.large_dense_serving_iteration_cost()
    assert cost.compute.band is not None
    assert cost.compute.derivation is not None
    inputs = cost.compute.derivation.inputs
    assert set(inputs) == {"flop", "bytes", "peak", "memory_bandwidth"}
    assert inputs["flop"].band is None
    assert inputs["bytes"].band is None
