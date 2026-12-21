import pytest
from pydantic import ValidationError

from orrery.common import (
    CheckpointCost,
    FakePerformanceModel,
    HuggingFaceModel,
    ParallelPlan,
    Provenance,
    StorageSpec,
    Unit,
    Value,
    check_round_trip,
    fixtures,
)

_FAKE = FakePerformanceModel()


def _v(magnitude: float, unit: Unit, provenance: Provenance = Provenance.MODELED) -> Value:
    return Value(magnitude=magnitude, unit=unit, provenance=provenance)


def _cost(**fields: Value) -> CheckpointCost:
    base = {"size": _v(1.0, Unit.TB), "save": _v(2.0, Unit.S), "load": _v(1.0, Unit.S)}
    return CheckpointCost(**(base | fields))


def test_a_checkpoint_cost_reads_back_from_its_json() -> None:
    check_round_trip(_cost())
    check_round_trip(fixtures.large_dense_checkpoint_cost())


@pytest.mark.parametrize(
    ("field", "value", "problem"),
    [
        ("size", _v(0.0, Unit.TB), "checkpoint size must be positive"),
        ("size", _v(1.0, Unit.S), "checkpoint size must measure data"),
        ("size", _v(1.0, Unit.TB, Provenance.ASSUMED), "checkpoint size must be modeled"),
        ("save", _v(0.0, Unit.S), "checkpoint save must be positive"),
        ("save", _v(1.0, Unit.TB), "checkpoint save must measure time"),
        ("save", _v(1.0, Unit.S, Provenance.MEASURED), "checkpoint save must be modeled"),
        ("load", _v(0.0, Unit.S), "checkpoint load must be positive"),
        ("load", _v(1.0, Unit.TB), "checkpoint load must measure time"),
        ("load", _v(1.0, Unit.S, Provenance.EXTRAPOLATED), "checkpoint load must be modeled"),
    ],
)
def test_a_checkpoint_cost_is_modeled_positive_size_and_times(
    field: str, value: Value, problem: str
) -> None:
    with pytest.raises(ValidationError, match=problem):
        _cost(**{field: value})


# The fake's checkpoint model.


def _checkpoint(
    storage: StorageSpec | None = None, model: HuggingFaceModel | None = None
) -> CheckpointCost:
    preset = fixtures.large_dense_preset()
    cluster = preset.cluster
    if storage is not None:
        cluster = cluster.model_copy(update={"storage": storage})
    return _FAKE.checkpoint(model or preset.model, preset.plan, cluster)


def _storage(read: float, write: float) -> StorageSpec:
    storage = fixtures.large_dense_preset().cluster.storage
    return storage.model_copy(
        update={
            "read_bandwidth": storage.read_bandwidth.model_copy(update={"magnitude": read}),
            "write_bandwidth": storage.write_bandwidth.model_copy(update={"magnitude": write}),
        }
    )


def test_a_checkpoint_holds_weights_and_optimizer_state() -> None:
    cost = fixtures.large_dense_checkpoint_cost()
    params = 70.55e9  # the large dense preset's parameters, to 0.1%
    assert cost.size.to(Unit.B).magnitude == pytest.approx(14 * params, rel=1e-3)
    assert cost.size.band is None


def test_saving_and_loading_take_size_over_storage_bandwidth() -> None:
    storage = fixtures.large_dense_preset().cluster.storage
    cost = fixtures.large_dense_checkpoint_cost()
    size = cost.size.to(Unit.B).magnitude
    assert cost.save.magnitude == pytest.approx(
        size / storage.write_bandwidth.to(Unit.B_PER_S).magnitude
    )
    assert cost.load.magnitude == pytest.approx(
        size / storage.read_bandwidth.to(Unit.B_PER_S).magnitude
    )


def test_faster_storage_saves_and_loads_faster() -> None:
    slow = _checkpoint(_storage(read=1.0, write=500.0))
    fast = _checkpoint(_storage(read=2.0, write=1000.0))
    assert fast.save.magnitude == pytest.approx(slow.save.magnitude / 2)
    assert fast.load.magnitude == pytest.approx(slow.load.magnitude / 2)
    assert fast.size == slow.size


def test_a_bigger_model_takes_longer_to_checkpoint() -> None:
    small = _checkpoint(model=fixtures.tiny_dense_model())
    large = _checkpoint()
    assert small.size.magnitude < large.size.magnitude
    assert small.save.magnitude < large.save.magnitude
    assert small.load.magnitude < large.load.magnitude


def test_the_plan_does_not_change_the_checkpoint() -> None:
    preset = fixtures.large_dense_preset()
    other = ParallelPlan(
        tensor_model_parallel_size=8,
        data_parallel_size=16,
        zero_stage=1,
        micro_batch_size=1,
        global_batch_size=16,
        seq_length=4096,
    )
    assert _FAKE.checkpoint(preset.model, other, preset.cluster) == _checkpoint()


def test_checkpoint_times_carry_the_fakes_band_and_their_inputs() -> None:
    cost = fixtures.large_dense_checkpoint_cost()
    assert cost.save.band is not None
    assert cost.save.derivation is not None
    assert set(cost.save.derivation.inputs) == {"size", "storage_write_bandwidth"}
    assert cost.load.derivation is not None
    assert set(cost.load.derivation.inputs) == {"size", "storage_read_bandwidth"}


def test_a_checkpoint_holds_every_expert() -> None:
    size = _checkpoint(model=fixtures.moe_model()).size.to(Unit.B).magnitude
    # Mixtral-8x7B: 46.7B parameters in all, 12.9B active per token (2 of 8 experts).
    assert size == pytest.approx(14 * 46.7e9, rel=1e-2)
