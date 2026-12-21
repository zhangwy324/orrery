"""The units a Value may carry, and conversion between units of one dimension."""

from enum import StrEnum


class Dimension(StrEnum):
    """What a unit measures. Values convert only between units of the same dimension.

    ``COMPUTE_RATE`` counts floating-point operations; ``OP_RATE`` counts integer ones
    (INT8 tensor peaks), so neither passes for the other. ``ACCELERATOR_TIME`` is time
    summed over accelerators (GPU-hours), kept apart from wall time.
    """

    TIME = "time"
    DATA = "data"
    COMPUTE = "compute"
    COMPUTE_RATE = "compute_rate"
    OP_RATE = "op_rate"
    DATA_RATE = "data_rate"
    TOKENS = "tokens"
    TOKEN_RATE = "token_rate"
    ACCELERATOR_TIME = "accelerator_time"
    RATIO = "ratio"


class UnitError(ValueError):
    """An unknown unit, or a conversion between units of different dimensions."""


class Unit(StrEnum):
    """A unit a Value may carry. Its value is its symbol, which is how JSON and YAML write it.

    Decimal prefixes are powers of 1000 (GB = 1e9 B), binary ones powers of 1024
    (GiB = 2**30 B). ``Unit("GB")`` parses a symbol; an unknown one raises ``UnitError``.
    """

    NS = "ns"
    US = "us"
    MS = "ms"
    S = "s"
    MIN = "min"
    H = "h"
    D = "d"
    B = "B"
    KB = "KB"
    MB = "MB"
    GB = "GB"
    TB = "TB"
    PB = "PB"
    KIB = "KiB"
    MIB = "MiB"
    GIB = "GiB"
    TIB = "TiB"
    FLOP = "FLOP"
    GFLOP = "GFLOP"
    TFLOP = "TFLOP"
    PFLOP = "PFLOP"
    EFLOP = "EFLOP"
    FLOP_PER_S = "FLOP/s"
    GFLOP_PER_S = "GFLOP/s"
    TFLOP_PER_S = "TFLOP/s"
    PFLOP_PER_S = "PFLOP/s"
    OP_PER_S = "OP/s"
    TOP_PER_S = "TOP/s"
    B_PER_S = "B/s"
    MB_PER_S = "MB/s"
    GB_PER_S = "GB/s"
    TB_PER_S = "TB/s"
    GBIT_PER_S = "Gbit/s"
    TOKENS = "tokens"
    TOKENS_PER_S = "tokens/s"
    GPU_S = "GPU-s"
    GPU_H = "GPU-h"
    ONE = "1"
    PERCENT = "%"

    @classmethod
    def _missing_(cls, value: object) -> "Unit":
        raise UnitError(f"unknown unit {value!r}")

    @property
    def dimension(self) -> Dimension:
        """What this unit measures."""
        return _SCALE[self][0]

    @property
    def factor(self) -> float:
        """This unit's size in its dimension's base unit (the unit whose factor is 1)."""
        return _SCALE[self][1]


_SCALE: dict[Unit, tuple[Dimension, float]] = {
    Unit.NS: (Dimension.TIME, 1e-9),
    Unit.US: (Dimension.TIME, 1e-6),
    Unit.MS: (Dimension.TIME, 1e-3),
    Unit.S: (Dimension.TIME, 1.0),
    Unit.MIN: (Dimension.TIME, 60.0),
    Unit.H: (Dimension.TIME, 3600.0),
    Unit.D: (Dimension.TIME, 86400.0),
    Unit.B: (Dimension.DATA, 1.0),
    Unit.KB: (Dimension.DATA, 1e3),
    Unit.MB: (Dimension.DATA, 1e6),
    Unit.GB: (Dimension.DATA, 1e9),
    Unit.TB: (Dimension.DATA, 1e12),
    Unit.PB: (Dimension.DATA, 1e15),
    Unit.KIB: (Dimension.DATA, 2.0**10),
    Unit.MIB: (Dimension.DATA, 2.0**20),
    Unit.GIB: (Dimension.DATA, 2.0**30),
    Unit.TIB: (Dimension.DATA, 2.0**40),
    Unit.FLOP: (Dimension.COMPUTE, 1.0),
    Unit.GFLOP: (Dimension.COMPUTE, 1e9),
    Unit.TFLOP: (Dimension.COMPUTE, 1e12),
    Unit.PFLOP: (Dimension.COMPUTE, 1e15),
    Unit.EFLOP: (Dimension.COMPUTE, 1e18),
    Unit.FLOP_PER_S: (Dimension.COMPUTE_RATE, 1.0),
    Unit.GFLOP_PER_S: (Dimension.COMPUTE_RATE, 1e9),
    Unit.TFLOP_PER_S: (Dimension.COMPUTE_RATE, 1e12),
    Unit.PFLOP_PER_S: (Dimension.COMPUTE_RATE, 1e15),
    Unit.OP_PER_S: (Dimension.OP_RATE, 1.0),
    Unit.TOP_PER_S: (Dimension.OP_RATE, 1e12),
    Unit.B_PER_S: (Dimension.DATA_RATE, 1.0),
    Unit.MB_PER_S: (Dimension.DATA_RATE, 1e6),
    Unit.GB_PER_S: (Dimension.DATA_RATE, 1e9),
    Unit.TB_PER_S: (Dimension.DATA_RATE, 1e12),
    Unit.GBIT_PER_S: (Dimension.DATA_RATE, 1e9 / 8),
    Unit.TOKENS: (Dimension.TOKENS, 1.0),
    Unit.TOKENS_PER_S: (Dimension.TOKEN_RATE, 1.0),
    Unit.GPU_S: (Dimension.ACCELERATOR_TIME, 1.0),
    Unit.GPU_H: (Dimension.ACCELERATOR_TIME, 3600.0),
    Unit.ONE: (Dimension.RATIO, 1.0),
    Unit.PERCENT: (Dimension.RATIO, 1e-2),
}


def convert(magnitude: float, from_unit: Unit, to_unit: Unit) -> float:
    """``magnitude`` in ``from_unit``, expressed in ``to_unit``.

    Raises ``UnitError`` if their dimensions differ.
    """
    if from_unit.dimension is not to_unit.dimension:
        raise UnitError(
            f"cannot convert {from_unit.value!r} ({from_unit.dimension}) "
            f"to {to_unit.value!r} ({to_unit.dimension})"
        )
    if from_unit is to_unit:
        return magnitude
    return magnitude * from_unit.factor / to_unit.factor
