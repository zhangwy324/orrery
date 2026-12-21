import math
from typing import Any

import pytest
from pydantic import ValidationError

from orrery.common import (
    FakePerformanceModel,
    FrozenMap,
    HuggingFaceModel,
    Precision,
    Provenance,
    ServingLayout,
    ServingMemory,
    Unit,
    Value,
    check_round_trip,
    fixtures,
    freeze_json,
)

_FAKE = FakePerformanceModel()


def _v(
    magnitude: float, unit: Unit = Unit.GIB, provenance: Provenance = Provenance.MODELED
) -> Value:
    return Value(magnitude=magnitude, unit=unit, provenance=provenance)


def _fields(**changes: Value) -> dict[str, Any]:
    base = {
        "weights": _v(16.0),
        "kv_cache_per_token": _v(20.0, Unit.KIB),
        "capacity": _v(76.0),
        "kv_tokens": _v(1000.0, Unit.TOKENS),
    }
    return base | changes


# The contract.


def test_a_serving_memory_round_trips() -> None:
    check_round_trip(ServingMemory(**_fields()))
    check_round_trip(fixtures.large_dense_serving_memory())


@pytest.mark.parametrize(
    ("field", "value", "problem"),
    [
        ("weights", _v(16.0, provenance=Provenance.ASSUMED), "serving weights must be modeled"),
        ("weights", _v(0.0), "serving weights must be positive"),
        ("weights", _v(16.0, Unit.S), "serving weights must measure data"),
        ("kv_cache_per_token", _v(0.0), "KV cache per token must be positive"),
        (
            "kv_cache_per_token",
            _v(1.0, provenance=Provenance.MEASURED),
            "KV cache per token must be modeled",
        ),
        ("capacity", _v(0.0), "serving capacity must be positive"),
        ("capacity", _v(76.0, Unit.GB_PER_S), "serving capacity must measure data"),
        ("kv_tokens", _v(-1.0, Unit.TOKENS), "KV tokens must be non-negative"),
        ("kv_tokens", _v(1000.0), "KV tokens must measure tokens"),
        (
            "kv_tokens",
            _v(1000.0, Unit.TOKENS, Provenance.ASSUMED),
            "KV tokens must be modeled",
        ),
    ],
)
def test_serving_memory_is_modeled_data_and_tokens(field: str, value: Value, problem: str) -> None:
    with pytest.raises(ValidationError, match=problem):
        ServingMemory(**_fields(**{field: value}))


def test_kv_tokens_are_a_whole_count_that_may_be_zero() -> None:
    ServingMemory(**_fields(kv_tokens=_v(0.0, Unit.TOKENS)))
    with pytest.raises(ValidationError, match=r"KV tokens must be a whole count, not 1000\.5"):
        ServingMemory(**_fields(kv_tokens=_v(1000.5, Unit.TOKENS)))


def test_the_weights_and_kv_tokens_must_fit_the_capacity() -> None:
    # 16 GiB of weights leave 60 GiB: 3,145,728 tokens of 20 KiB each, and not one more.
    full = 60 * 2**30 // (20 * 2**10)
    ServingMemory(**_fields(kv_tokens=_v(full, Unit.TOKENS)))
    with pytest.raises(ValidationError, match="more than the capacity"):
        ServingMemory(**_fields(kv_tokens=_v(full + 1, Unit.TOKENS)))
    # Units are compared in bytes: 16,384 MiB is the 16 GiB above.
    ServingMemory(**_fields(weights=_v(16 * 1024.0, Unit.MIB), kv_tokens=_v(full, Unit.TOKENS)))
    with pytest.raises(ValidationError, match="more than the capacity"):
        ServingMemory(**_fields(weights=_v(77.0), kv_tokens=_v(0.0, Unit.TOKENS)))


# The fake's serving memory.


def _held(model: HuggingFaceModel | None = None, **layout: Any) -> ServingMemory:
    preset = fixtures.large_dense_preset()
    base = fixtures.large_dense_serving_layout()
    return _FAKE.serving_memory(
        model or preset.model,
        ServingLayout.model_validate({**dict(base), **layout}),
        preset.cluster,
    )


def _tokens(memory: ServingMemory) -> float:
    return memory.kv_tokens.to(Unit.TOKENS).magnitude


def test_an_fp8_kv_cache_holds_twice_the_tokens_of_a_bf16_one() -> None:
    fp8 = _held(kv_cache_precision=Precision.FP8)
    bf16 = _held(kv_cache_precision=Precision.BF16)
    assert fp8.weights == bf16.weights
    assert fp8.kv_cache_per_token.magnitude * 2 == bf16.kv_cache_per_token.magnitude
    # Each is a floor of the same free memory, so FP8 holds 2n or 2n + 1 tokens.
    assert _tokens(fp8) - 2 * _tokens(bf16) in (0, 1)


def test_more_tensor_parallelism_holds_more_tokens() -> None:
    tp4 = _held(tensor_parallel_size=4)
    tp8 = _held(tensor_parallel_size=8)
    assert _tokens(tp8) > 2 * _tokens(tp4)
    assert tp8.kv_cache_per_token.magnitude * 2 == tp4.kv_cache_per_token.magnitude
    assert tp8.weights.magnitude * 2 == tp4.weights.magnitude


def test_pipeline_stages_split_the_weights_and_kv_cache_as_tensor_ranks_do() -> None:
    assert _held(tensor_parallel_size=4, pipeline_parallel_size=2) == _held(tensor_parallel_size=8)


def test_the_large_dense_replica_holds_what_its_config_gives() -> None:
    # Llama 3 70B: 80 layers, 8 KV heads of 128, so 2 * 80 * 1,024 FP8 bytes a token, over
    # 8 accelerators; its 70.6B BF16 weights over 8 too; 95% of the H100's 80 GiB usable.
    memory = fixtures.large_dense_serving_memory()
    per_token = memory.kv_cache_per_token.to(Unit.B).magnitude
    weights = memory.weights.to(Unit.B).magnitude
    capacity = memory.capacity.to(Unit.B).magnitude
    assert per_token == 2 * 80 * 1024 / 8
    assert 70.5e9 < weights * 8 / 2 < 70.6e9
    assert capacity == 0.95 * 80 * 2**30
    assert _tokens(memory) == math.floor((capacity - weights) / per_token)
    assert 3.1e6 < _tokens(memory) < 3.2e6


def test_serving_memory_is_exact_and_derived_from_its_parts() -> None:
    memory = fixtures.large_dense_serving_memory()
    for value in (memory.weights, memory.kv_cache_per_token, memory.capacity, memory.kv_tokens):
        assert value.provenance is Provenance.MODELED
        assert value.band is None
        assert value.derivation is not None
        assert value.derivation.formula.startswith("fake: ")
    assert memory.kv_tokens.derivation is not None
    inputs = memory.kv_tokens.derivation.inputs
    assert set(inputs) == {"capacity", "weights", "kv_cache_per_token"}


def test_weights_beyond_the_usable_memory_are_refused() -> None:
    preset = fixtures.large_dense_preset()
    config = preset.model.config
    assert isinstance(config, FrozenMap)
    one_fp8: dict[str, Any] = {"tensor_parallel_size": 1, "weight_precision": Precision.FP8}
    assert _tokens(_held(**one_fp8)) > 0  # 65.7 GiB of FP8 weights fit, with room
    deeper = HuggingFaceModel(config=freeze_json({**config, "num_hidden_layers": 95}))
    with pytest.raises(ValueError, match=r"77\.7 GiB an accelerator, more than H100-SXM5's"):
        _held(deeper, **one_fp8)


def test_weights_that_fill_the_usable_memory_exactly_fit_with_no_room_for_tokens() -> None:
    tiny = fixtures.tiny_dense_model()
    cluster = fixtures.one_node_cluster()
    weights = _FAKE.serving_memory(tiny, ServingLayout(), cluster).weights.to(Unit.B)
    node = cluster.node
    memory = Value(magnitude=weights.magnitude / 0.95, unit=Unit.B, provenance=Provenance.ASSUMED)
    accelerator = node.accelerator.model_copy(update={"memory": memory})
    exact = cluster.model_copy(
        update={"node": node.model_copy(update={"accelerator": accelerator})}
    )
    held = _FAKE.serving_memory(tiny, ServingLayout(), exact)
    # Guards the setup: 95% of this memory is exactly the weights, so nothing is left free.
    assert held.capacity.to(Unit.B).magnitude == weights.magnitude
    assert _tokens(held) == 0


def test_layouts_that_cannot_run_are_refused() -> None:
    with pytest.raises(ValueError, match="needs 1024 accelerators, the cluster has 128"):
        _held(pipeline_parallel_size=128)
    with pytest.raises(ValueError, match="expert parallelism needs a mixture-of-experts model"):
        _held(expert_parallel_size=2)


@pytest.mark.parametrize(
    ("precision", "bytes_"),
    [
        (Precision.FP32, 4),
        (Precision.BF16, 2),
        (Precision.FP16, 2),
        (Precision.FP8, 1),
        (Precision.INT8, 1),
        (Precision.INT4, 0.5),
        (Precision.FP4, 0.5),
    ],
)
def test_weights_and_kv_cache_take_their_precisions_bytes(
    precision: Precision, bytes_: float
) -> None:
    # Llama 3 70B over 8 accelerators: 70.6B weights, and 2 * 80 * 1,024 KV elements a token.
    memory = _held(weight_precision=precision, kv_cache_precision=precision)
    weights = memory.weights.to(Unit.B).magnitude
    assert weights == pytest.approx(70_552_387_584 * bytes_ / 8, rel=1e-12)
    per_token = memory.kv_cache_per_token.to(Unit.B).magnitude
    assert per_token == pytest.approx(2 * 80 * 1024 * bytes_ / 8, rel=1e-12)


def test_a_mixture_of_two_experts_may_be_split_by_expert_parallelism() -> None:
    config = fixtures.moe_model().config
    assert isinstance(config, FrozenMap)
    two = HuggingFaceModel(
        config=freeze_json({**config, "num_local_experts": 2, "num_experts_per_tok": 1})
    )
    split = _held(two, tensor_parallel_size=8, expert_parallel_size=2)
    assert split.weights == _held(two, tensor_parallel_size=8).weights
