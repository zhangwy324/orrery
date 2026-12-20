from collections.abc import Callable

import pytest
from pydantic import JsonValue

from orrery.common import Contract, HuggingFaceModel, check_round_trip, fixtures

_MODELS: list[Callable[[], HuggingFaceModel]] = [
    fixtures.tiny_dense_model,
    fixtures.large_dense_model,
    fixtures.moe_model,
]


@pytest.mark.parametrize("make", _MODELS)
def test_every_fixture_passes_conformance(make: Callable[[], Contract]) -> None:
    check_round_trip(make())


@pytest.mark.parametrize("make", _MODELS)
def test_each_call_returns_a_fresh_equal_fixture(make: Callable[[], Contract]) -> None:
    a, b = make(), make()
    assert a == b
    assert a is not b


def _config(model: HuggingFaceModel) -> dict[str, JsonValue]:
    assert isinstance(model.config, dict)
    return model.config


def test_the_model_fixtures_span_tiny_dense_large_dense_and_moe() -> None:
    tiny = _config(fixtures.tiny_dense_model())
    large = _config(fixtures.large_dense_model())
    moe = _config(fixtures.moe_model())
    assert tiny["hidden_size"] == 256
    shape = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads")
    shape += ("num_key_value_heads", "vocab_size", "max_position_embeddings", "rope_theta")
    assert tuple(large[k] for k in shape) == (8192, 28672, 80, 64, 8, 128256, 8192, 500000.0)
    assert tuple(moe[k] for k in shape) == (4096, 14336, 32, 32, 8, 32000, 32768, 1000000.0)
    assert (moe["num_local_experts"], moe["num_experts_per_tok"]) == (8, 2)
    assert "num_local_experts" not in tiny
    assert "num_local_experts" not in large
