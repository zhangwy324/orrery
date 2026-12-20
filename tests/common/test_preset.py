import pytest
from pydantic import ValidationError

from orrery.common import (
    Derivation,
    ParallelPlan,
    Preset,
    Provenance,
    Unit,
    Value,
    check_round_trip,
    fixtures,
)


def _preset(**fields: object) -> Preset:
    fixture = fixtures.large_dense_preset()
    base = {name: getattr(fixture, name) for name in Preset.model_fields}
    return Preset(**{**base, **fields})  # pyright: ignore[reportArgumentType]


def _tokens(unit: Unit = Unit.TOKENS, source: str | None = "a citation") -> Value:
    derivation = Derivation(formula="catalogue value", source=source)
    return Value(magnitude=1e12, unit=unit, provenance=Provenance.ASSUMED, derivation=derivation)


def test_the_preset_fixture_is_self_contained_and_round_trips() -> None:
    preset = fixtures.large_dense_preset()
    assert preset.plan.world_size == preset.cluster.accelerator_count == 128
    assert preset.training_tokens.to(Unit.TOKENS).magnitude == 15e12
    check_round_trip(preset)


def test_a_plan_may_use_part_of_the_cluster() -> None:
    plan = ParallelPlan(data_parallel_size=8, micro_batch_size=1, global_batch_size=8)
    assert _preset(plan=plan).plan.world_size == 8


def test_a_plan_larger_than_the_cluster_is_refused() -> None:
    plan = ParallelPlan(
        tensor_model_parallel_size=8,
        data_parallel_size=32,
        micro_batch_size=1,
        global_batch_size=32,
    )
    with pytest.raises(ValidationError, match="needs 256 accelerators, but the cluster has 128"):
        _preset(plan=plan)


def test_training_tokens_are_tokens_with_a_source() -> None:
    assert _preset(training_tokens=_tokens()).training_tokens == _tokens()
    with pytest.raises(ValidationError, match="training tokens must measure tokens"):
        _preset(training_tokens=_tokens(unit=Unit.S))
    with pytest.raises(ValidationError, match="naming their source"):
        _preset(training_tokens=_tokens(source=None))
    bare = Value(magnitude=1e12, unit=Unit.TOKENS, provenance=Provenance.ASSUMED)
    with pytest.raises(ValidationError, match="naming their source"):
        _preset(training_tokens=bare)


@pytest.mark.parametrize("field", ["name", "model_source", "cluster_source", "plan_source"])
def test_every_part_names_its_source(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        _preset(**{field: ""})
