import pytest

from orrery.common import Dimension, UnitError, convert, dimension, units


@pytest.mark.parametrize(
    ("magnitude", "from_unit", "to_unit", "expected"),
    [
        (1.5, "h", "s", 5400.0),
        (250.0, "ms", "s", 0.25),
        (2.0, "d", "min", 2880.0),
        (1.0, "KiB", "B", 1024.0),
        (1.0, "MiB", "KiB", 1024.0),
        (1.0, "GiB", "B", 2.0**30),
        (1.0, "TiB", "GiB", 1024.0),
        (1.0, "PB", "TB", 1000.0),
        (1.0, "GB", "MB", 1000.0),
        (400.0, "Gbit/s", "GB/s", 50.0),
        (989.0, "TFLOP/s", "PFLOP/s", 0.989),
        (3.0, "EFLOP", "FLOP", 3e18),
        (45.0, "%", "1", 0.45),
    ],
)
def test_convert_between_units_of_one_dimension(
    magnitude: float, from_unit: str, to_unit: str, expected: float
) -> None:
    assert convert(magnitude, from_unit, to_unit) == pytest.approx(expected)


def test_convert_to_the_same_unit_returns_the_magnitude_unchanged() -> None:
    assert convert(0.1, "ms", "ms") == 0.1
    assert convert(3.3, "%", "%") == 3.3  # 3.3 * 0.01 / 0.01 is not exactly 3.3


def test_convert_round_trip_returns_the_magnitude() -> None:
    assert convert(convert(7.25, "TiB", "MB"), "MB", "TiB") == pytest.approx(7.25)


def test_convert_rejects_units_of_different_dimensions() -> None:
    with pytest.raises(UnitError, match="cannot convert 's' \\(time\\) to 'B' \\(data\\)"):
        convert(1.0, "s", "B")


def test_convert_rejects_a_rate_for_its_amount() -> None:
    with pytest.raises(UnitError):
        convert(1.0, "FLOP/s", "FLOP")


@pytest.mark.parametrize("unit", ["sec", "gb", "", "tokens/min"])
def test_unknown_units_are_rejected(unit: str) -> None:
    with pytest.raises(UnitError, match="unknown unit"):
        dimension(unit)
    with pytest.raises(UnitError, match="unknown unit"):
        convert(1.0, unit, "s")
    with pytest.raises(UnitError, match="unknown unit"):
        convert(1.0, "s", unit)


def test_dimension_names_what_a_unit_measures() -> None:
    assert dimension("ms") is Dimension.TIME
    assert dimension("MiB") is Dimension.DATA
    assert dimension("tokens/s") is Dimension.TOKEN_RATE


def test_every_dimension_has_units() -> None:
    assert {dimension(unit) for unit in units()} == set(Dimension)
