import pytest

from orrery.common import Dimension, Unit, UnitError, convert


@pytest.mark.parametrize(
    ("magnitude", "from_unit", "to_unit", "expected"),
    [
        (1.5, Unit.H, Unit.S, 5400.0),
        (250.0, Unit.MS, Unit.S, 0.25),
        (2.0, Unit.D, Unit.MIN, 2880.0),
        (1.0, Unit.KIB, Unit.B, 1024.0),
        (1.0, Unit.MIB, Unit.KIB, 1024.0),
        (1.0, Unit.GIB, Unit.B, 2.0**30),
        (1.0, Unit.TIB, Unit.GIB, 1024.0),
        (1.0, Unit.PB, Unit.TB, 1000.0),
        (1.0, Unit.GB, Unit.MB, 1000.0),
        (400.0, Unit.GBIT_PER_S, Unit.GB_PER_S, 50.0),
        (989.0, Unit.TFLOP_PER_S, Unit.PFLOP_PER_S, 0.989),
        (1979.0, Unit.TOP_PER_S, Unit.OP_PER_S, 1.979e15),
        (3.0, Unit.EFLOP, Unit.FLOP, 3e18),
        (45.0, Unit.PERCENT, Unit.ONE, 0.45),
        (2.0, Unit.GPU_H, Unit.GPU_S, 7200.0),
    ],
)
def test_convert_between_units_of_one_dimension(
    magnitude: float, from_unit: Unit, to_unit: Unit, expected: float
) -> None:
    assert convert(magnitude, from_unit, to_unit) == pytest.approx(expected)


def test_convert_to_the_same_unit_returns_the_magnitude_unchanged() -> None:
    assert convert(0.1, Unit.MS, Unit.MS) == 0.1
    assert convert(3.3, Unit.PERCENT, Unit.PERCENT) == 3.3  # 3.3 * 0.01 / 0.01 is not 3.3


def test_convert_round_trip_returns_the_magnitude() -> None:
    assert convert(convert(7.25, Unit.TIB, Unit.MB), Unit.MB, Unit.TIB) == pytest.approx(7.25)


def test_convert_rejects_units_of_different_dimensions() -> None:
    with pytest.raises(UnitError, match="cannot convert 's' \\(time\\) to 'B' \\(data\\)"):
        convert(1.0, Unit.S, Unit.B)


def test_convert_rejects_a_rate_for_its_amount() -> None:
    with pytest.raises(UnitError):
        convert(1.0, Unit.FLOP_PER_S, Unit.FLOP)


@pytest.mark.parametrize(
    ("from_unit", "to_unit"),
    [
        (Unit.TOP_PER_S, Unit.TFLOP_PER_S),
        (Unit.TFLOP_PER_S, Unit.TOP_PER_S),
        (Unit.OP_PER_S, Unit.FLOP_PER_S),
    ],
)
def test_integer_ops_and_flops_per_second_do_not_convert(from_unit: Unit, to_unit: Unit) -> None:
    with pytest.raises(UnitError, match="op_rate"):
        convert(1.0, from_unit, to_unit)


def test_a_unit_parses_from_its_symbol() -> None:
    assert Unit("GB/s") is Unit.GB_PER_S
    assert Unit("%") is Unit.PERCENT
    assert Unit.TOKENS_PER_S.value == "tokens/s"


@pytest.mark.parametrize("symbol", ["sec", "gb", "", "tokens/min"])
def test_unknown_unit_symbols_are_rejected(symbol: str) -> None:
    with pytest.raises(UnitError, match="unknown unit"):
        Unit(symbol)


def test_a_unit_names_what_it_measures() -> None:
    assert Unit.MS.dimension is Dimension.TIME
    assert Unit.MIB.dimension is Dimension.DATA
    assert Unit.TOKENS_PER_S.dimension is Dimension.TOKEN_RATE
    assert Unit("TOP/s").dimension is Dimension.OP_RATE


def test_every_dimension_has_units_and_one_base_unit() -> None:
    assert {unit.dimension for unit in Unit} == set(Dimension)
    for dim in Dimension:
        assert len([u for u in Unit if u.dimension is dim and u.factor == 1.0]) == 1


def test_accelerator_hours_are_not_wall_time() -> None:
    with pytest.raises(UnitError, match="accelerator_time"):
        convert(1.0, Unit.GPU_H, Unit.H)
