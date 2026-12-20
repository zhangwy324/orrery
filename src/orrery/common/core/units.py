"""The units a Value may carry, and conversion between units of one dimension."""

from enum import StrEnum


class Dimension(StrEnum):
    """What a unit measures. Values convert only between units of the same dimension."""

    TIME = "time"
    DATA = "data"
    COMPUTE = "compute"
    COMPUTE_RATE = "compute_rate"
    DATA_RATE = "data_rate"
    TOKENS = "tokens"
    TOKEN_RATE = "token_rate"
    RATIO = "ratio"


class UnitError(ValueError):
    """An unknown unit, or a conversion between units of different dimensions."""


# Each unit's dimension and its size in the dimension's base unit (the entry with factor 1).
# Decimal prefixes are powers of 1000 (GB = 1e9 B), binary ones powers of 1024 (GiB = 2**30 B).
_UNITS: dict[str, tuple[Dimension, float]] = {
    "ns": (Dimension.TIME, 1e-9),
    "us": (Dimension.TIME, 1e-6),
    "ms": (Dimension.TIME, 1e-3),
    "s": (Dimension.TIME, 1.0),
    "min": (Dimension.TIME, 60.0),
    "h": (Dimension.TIME, 3600.0),
    "d": (Dimension.TIME, 86400.0),
    "B": (Dimension.DATA, 1.0),
    "KB": (Dimension.DATA, 1e3),
    "MB": (Dimension.DATA, 1e6),
    "GB": (Dimension.DATA, 1e9),
    "TB": (Dimension.DATA, 1e12),
    "PB": (Dimension.DATA, 1e15),
    "KiB": (Dimension.DATA, 2.0**10),
    "MiB": (Dimension.DATA, 2.0**20),
    "GiB": (Dimension.DATA, 2.0**30),
    "TiB": (Dimension.DATA, 2.0**40),
    "FLOP": (Dimension.COMPUTE, 1.0),
    "GFLOP": (Dimension.COMPUTE, 1e9),
    "TFLOP": (Dimension.COMPUTE, 1e12),
    "PFLOP": (Dimension.COMPUTE, 1e15),
    "EFLOP": (Dimension.COMPUTE, 1e18),
    "FLOP/s": (Dimension.COMPUTE_RATE, 1.0),
    "GFLOP/s": (Dimension.COMPUTE_RATE, 1e9),
    "TFLOP/s": (Dimension.COMPUTE_RATE, 1e12),
    "PFLOP/s": (Dimension.COMPUTE_RATE, 1e15),
    "B/s": (Dimension.DATA_RATE, 1.0),
    "MB/s": (Dimension.DATA_RATE, 1e6),
    "GB/s": (Dimension.DATA_RATE, 1e9),
    "TB/s": (Dimension.DATA_RATE, 1e12),
    "Gbit/s": (Dimension.DATA_RATE, 1e9 / 8),
    "tokens": (Dimension.TOKENS, 1.0),
    "tokens/s": (Dimension.TOKEN_RATE, 1.0),
    "1": (Dimension.RATIO, 1.0),
    "%": (Dimension.RATIO, 1e-2),
}


def _lookup(unit: str) -> tuple[Dimension, float]:
    try:
        return _UNITS[unit]
    except KeyError:
        raise UnitError(f"unknown unit {unit!r}") from None


def units() -> frozenset[str]:
    """Every unit a Value may carry."""
    return frozenset(_UNITS)


def dimension(unit: str) -> Dimension:
    """The dimension ``unit`` measures. Raises ``UnitError`` for an unknown unit."""
    return _lookup(unit)[0]


def convert(magnitude: float, from_unit: str, to_unit: str) -> float:
    """``magnitude`` in ``from_unit``, expressed in ``to_unit``.

    Raises ``UnitError`` if either unit is unknown or their dimensions differ.
    """
    from_dim, from_factor = _lookup(from_unit)
    to_dim, to_factor = _lookup(to_unit)
    if from_dim is not to_dim:
        raise UnitError(f"cannot convert {from_unit!r} ({from_dim}) to {to_unit!r} ({to_dim})")
    if from_unit == to_unit:
        return magnitude
    return magnitude * from_factor / to_factor
