import pytest
from pydantic import ValidationError

from orrery.common import (
    Provenance,
    RunEstimate,
    StepCost,
    Unit,
    Value,
    check_round_trip,
    fixtures,
)


def _v(magnitude: float, unit: Unit = Unit.S, provenance: Provenance = Provenance.MODELED) -> Value:
    return Value(magnitude=magnitude, unit=unit, provenance=provenance)


def _step(**fields: Value) -> StepCost:
    base = {
        "compute": _v(8.0),
        "communication": _v(1.0),
        "bubble": _v(0.5),
        "optimizer": _v(0.5),
        "total": _v(10.0),
        "mfu": _v(0.4, Unit.ONE),
    }
    return StepCost(**{**base, **fields})


def _run(**fields: object) -> RunEstimate:
    base: dict[str, object] = {
        "step": _step(),
        "steps": 100,
        "time": _v(1000.0),
        "accelerator_time": _v(8000.0, Unit.GPU_S),
        "flop": _v(1e18, Unit.FLOP),
        "throughput": _v(1e5, Unit.TOKENS_PER_S),
    }
    return RunEstimate(**{**base, **fields})  # pyright: ignore[reportArgumentType]


def test_a_step_cost_is_its_parts_and_their_total() -> None:
    step = _step()
    assert step.parts == (step.compute, step.communication, step.bubble, step.optimizer)
    check_round_trip(step)


def test_a_step_total_may_be_in_another_unit_than_its_parts() -> None:
    step = _step(compute=_v(8000.0, Unit.MS), total=_v(10.0))
    assert step.total.magnitude == 10.0


@pytest.mark.parametrize("total", [9.9, 10.1, 10.0 * (1 + 1e-8)])
def test_a_step_total_must_be_the_sum_of_its_parts(total: float) -> None:
    with pytest.raises(ValidationError, match="not the sum of its parts"):
        _step(total=_v(total))


def test_a_step_total_may_differ_from_the_sum_by_rounding() -> None:
    assert _step(total=_v(10.0 * (1 + 1e-12))).total.magnitude == pytest.approx(10.0)


def test_a_total_may_differ_from_the_sum_by_up_to_a_billionth_of_itself() -> None:
    # The parts add up to 1e9 + 1 s, exactly a billionth (the tolerance) over the total, so
    # an exclusive bound, or one that shrank as the total grew, would refuse them.
    step = _step(
        compute=_v(8e8), communication=_v(1e8), bubble=_v(5e7), optimizer=_v(5e7 + 1), total=_v(1e9)
    )
    assert step.total.magnitude == 1e9


@pytest.mark.parametrize("part", ["compute", "communication", "bubble", "optimizer", "total"])
@pytest.mark.parametrize(
    "provenance", [Provenance.MEASURED, Provenance.ASSUMED, Provenance.EXTRAPOLATED]
)
def test_every_step_value_is_modeled(part: str, provenance: Provenance) -> None:
    current = getattr(_step(), part)
    with pytest.raises(ValidationError, match=f"must be modeled, not {provenance}"):
        _step(**{part: _v(current.magnitude, current.unit, provenance)})


def test_mfu_is_modeled() -> None:
    with pytest.raises(ValidationError, match="MFU must be modeled"):
        _step(mfu=_v(0.4, Unit.ONE, Provenance.MEASURED))


@pytest.mark.parametrize("part", ["compute", "communication", "bubble", "optimizer", "total"])
def test_step_parts_are_times(part: str) -> None:
    with pytest.raises(ValidationError, match="must measure time"):
        _step(**{part: _v(1.0, Unit.B)})


def test_a_step_part_may_be_zero_but_not_negative() -> None:
    assert _step(bubble=_v(0.0), total=_v(9.5)).bubble.magnitude == 0.0
    with pytest.raises(ValidationError, match="bubble must be non-negative"):
        _step(bubble=_v(-0.5), total=_v(9.0))


def test_a_step_takes_some_time() -> None:
    zero = _v(0.0)
    with pytest.raises(ValidationError, match="step total must be positive"):
        _step(compute=zero, communication=zero, bubble=zero, optimizer=zero, total=zero)


@pytest.mark.parametrize(
    ("mfu", "problem"),
    [
        (_v(0.0, Unit.ONE), "must be positive"),
        (_v(1.01, Unit.ONE), "at most 1"),
        (_v(101.0, Unit.PERCENT), "at most 1"),
        (_v(0.4, Unit.S), "must measure ratio"),
    ],
)
def test_mfu_is_a_fraction_of_peak(mfu: Value, problem: str) -> None:
    with pytest.raises(ValidationError, match=problem):
        _step(mfu=mfu)


def test_mfu_may_be_a_percentage_or_full_peak() -> None:
    assert _step(mfu=_v(40.0, Unit.PERCENT)).mfu.unit is Unit.PERCENT
    assert _step(mfu=_v(1.0, Unit.ONE)).mfu.magnitude == 1.0


def test_a_run_estimate_is_its_steps_of_one_step_cost() -> None:
    run = _run()
    assert run.steps * run.step.total.magnitude == run.time.magnitude
    check_round_trip(run)
    assert _run(time=_v(1000.0 / 60, Unit.MIN)).time.unit is Unit.MIN


@pytest.mark.parametrize("time", [999.0, 1001.0])
def test_a_run_time_is_its_steps_times_the_step_total(time: float) -> None:
    with pytest.raises(ValidationError, match="is not 100 steps of the step's total"):
        _run(time=_v(time))


def test_a_run_has_at_least_one_step() -> None:
    with pytest.raises(ValidationError, match="steps"):
        _run(steps=0, time=_v(0.0))


@pytest.mark.parametrize(
    ("field", "value", "problem"),
    [
        ("time", _v(1000.0, Unit.GPU_S), "run time must measure time"),
        ("accelerator_time", _v(8000.0), "accelerator time must measure accelerator_time"),
        ("flop", _v(1e18, Unit.FLOP_PER_S), "run FLOP must measure compute"),
        ("throughput", _v(1e5, Unit.TOKENS), "throughput must measure token_rate"),
        ("time", _v(0.0), "run time must be positive"),
        ("accelerator_time", _v(0.0, Unit.GPU_S), "accelerator time must be positive"),
        ("flop", _v(0.0, Unit.FLOP), "run FLOP must be positive"),
        ("throughput", _v(0.0, Unit.TOKENS_PER_S), "throughput must be positive"),
        ("throughput", _v(1e5, Unit.TOKENS_PER_S, Provenance.MEASURED), "must be modeled"),
        ("accelerator_time", _v(1.0, Unit.GPU_H, Provenance.ASSUMED), "must be modeled"),
    ],
)
def test_run_values_are_modeled_and_of_their_dimension(
    field: str, value: Value, problem: str
) -> None:
    with pytest.raises(ValidationError, match=problem):
        _run(**{field: value})


def test_the_cost_fixtures_are_the_large_dense_preset_costed() -> None:
    step = fixtures.large_dense_step_cost()
    run = fixtures.large_dense_run_estimate()
    assert run.step == step
    preset = fixtures.large_dense_preset()
    assert run.steps * preset.plan.tokens_per_step >= preset.training_tokens.magnitude
    assert fixtures.large_dense_placement().accelerator_count == preset.plan.world_size
