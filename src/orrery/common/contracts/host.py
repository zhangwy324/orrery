"""The host Orrery runs on, and how efficiently it runs each kind of op."""

import itertools
from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, model_validator

from orrery.common.contracts.hardware import PeakCompute, check_measure, check_unique_precisions
from orrery.common.contracts.workload import Precision
from orrery.common.core import Contract, Dimension, Provenance, Value


class HostAccelerator(Contract):
    """The host's GPU as the profiler found it (FR-HW-3)."""

    name: str = Field(min_length=1)
    memory: Value
    compute_capability: tuple[Annotated[int, Field(ge=0)], Annotated[int, Field(ge=0)]] | None = (
        None
    )
    precisions: tuple[Precision, ...] = Field(min_length=1)
    peak_compute: tuple[PeakCompute, ...] = ()
    memory_bandwidth: Value | None = None
    driver_version: str | None = None
    cuda_version: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_measure(self.memory, Dimension.DATA, "accelerator memory")
        if self.memory_bandwidth is not None:
            check_measure(self.memory_bandwidth, Dimension.DATA_RATE, "memory bandwidth")
        if len(set(self.precisions)) != len(self.precisions):
            raise ValueError("a precision appears more than once")
        check_unique_precisions(self.peak_compute)
        missing = {p.precision for p in self.peak_compute} - set(self.precisions)
        if missing:
            raise ValueError(f"peak compute for unsupported precisions: {sorted(missing)}")
        return self


class HostProfile(Contract):
    """Facts about the host (NFR-1): CPU, memory, OS, GPU if any, and the torch build.

    ``accelerator`` is None on a CPU-only host.
    """

    cpu: str = Field(min_length=1)
    cpu_cores: int = Field(ge=1)
    memory: Value
    os: str = Field(min_length=1)
    accelerator: HostAccelerator | None = None
    torch_version: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_measure(self.memory, Dimension.DATA, "host memory")
        return self


class OpKind(StrEnum):
    """A kind of op the performance model costs with its own efficiency curve."""

    GEMM = "gemm"
    ATTENTION = "attention"
    ELEMENTWISE = "elementwise"
    NORM = "norm"
    REDUCTION = "reduction"
    MEMCPY = "memcpy"


class EfficiencyPoint(Contract):
    """One sample: an op of ``flop`` floating-point operations ran at ``efficiency`` times peak."""

    flop: float = Field(gt=0, allow_inf_nan=False)
    efficiency: float = Field(gt=0, le=1)


class EfficiencyCurve(Contract):
    """Efficiency against op size for one op kind and precision; sizes strictly increase.

    How to read between points is the performance model's choice (T8-D8).
    """

    op: OpKind
    precision: Precision
    points: tuple[EfficiencyPoint, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _increasing(self) -> Self:
        sizes = [p.flop for p in self.points]
        if any(a >= b for a, b in itertools.pairwise(sizes)):
            raise ValueError("efficiency points must have strictly increasing sizes")
        return self


class Calibration(Contract):
    """Per-op efficiency curves for one accelerator (PRD §6.2), with where they came from.

    Curves measured on the host are Measured; curves taken from a catalogue are Assumed.
    Each (op, precision) has at most one curve.
    """

    accelerator: str = Field(min_length=1)
    provenance: Provenance
    source: str = Field(min_length=1)
    curves: tuple[EfficiencyCurve, ...] = ()

    @model_validator(mode="after")
    def _unique(self) -> Self:
        if self.provenance not in (Provenance.MEASURED, Provenance.ASSUMED):
            raise ValueError("a calibration is measured on the host or assumed from a catalogue")
        keys = [(c.op, c.precision) for c in self.curves]
        if len(set(keys)) != len(keys):
            raise ValueError("an (op, precision) pair has more than one curve")
        return self

    def curve(self, op: OpKind, precision: Precision) -> EfficiencyCurve | None:
        """The curve for ``op`` at ``precision``, or None if none was measured."""
        return next((c for c in self.curves if (c.op, c.precision) == (op, precision)), None)
