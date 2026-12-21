"""The host Orrery runs on, and how efficiently it runs each kind of op."""

import itertools
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from orrery.common.contracts.hardware import PeakCompute, check_measure, check_unique_precisions
from orrery.common.contracts.workload import Precision
from orrery.common.core import Contract, Dimension, NonBlank, Provenance, Unit, Value


class HostAccelerator(Contract):
    """The host's GPU as the profiler found it (FR-HW-3)."""

    name: NonBlank
    memory: Value
    compute_capability: tuple[Annotated[int, Field(ge=0)], Annotated[int, Field(ge=0)]] | None = (
        None
    )
    precisions: tuple[Precision, ...] = Field(min_length=1)
    peak_compute: tuple[PeakCompute, ...] = ()
    memory_bandwidth: Value | None = None
    driver_version: NonBlank | None = None
    cuda_version: NonBlank | None = None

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

    ``cpu_cores`` counts logical CPUs, as ``os.cpu_count()`` reports them with no override
    (``PYTHON_CPU_COUNT``, ``-X cpu_count``): every hardware thread the OS schedules on, not
    physical cores, and not the share a process's affinity allows (T56-D1). ``accelerator``
    is None on a CPU-only host.
    """

    cpu: NonBlank
    cpu_cores: int = Field(ge=1)
    memory: Value
    os: NonBlank
    accelerator: HostAccelerator | None = None
    torch_version: NonBlank | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_measure(self.memory, Dimension.DATA, "host memory")
        return self


class OpKind(StrEnum):
    """A kind of op the performance model costs with its own efficiency curve.

    Compute-bound kinds (gemm, attention) are sized in FLOP and run at a fraction of peak
    compute; memory-bound ones (elementwise, norm, reduction, memcpy) are sized in bytes
    moved and run at a fraction of memory bandwidth (T27-D2).
    """

    GEMM = "gemm"
    ATTENTION = "attention"
    ELEMENTWISE = "elementwise"
    NORM = "norm"
    REDUCTION = "reduction"
    MEMCPY = "memcpy"

    @property
    def size_dimension(self) -> Dimension:
        """What this kind's sizes measure: ``COMPUTE`` (FLOP) or ``DATA`` (bytes moved)."""
        if self in (OpKind.GEMM, OpKind.ATTENTION):
            return Dimension.COMPUTE
        return Dimension.DATA


class EfficiencyPoint(Contract):
    """One sample: an op of ``size`` (in its curve's ``size_unit``) ran at ``efficiency``.

    Efficiency is the fraction of peak compute for a compute-bound op, and of memory
    bandwidth for a memory-bound one (``OpKind.size_dimension``).
    """

    size: float = Field(gt=0, allow_inf_nan=False)
    efficiency: float = Field(gt=0, le=1)


class EfficiencyCurve(Contract):
    """Efficiency against op size for one op kind and precision; sizes strictly increase.

    ``size_unit`` is the unit of every point's size and must measure the op kind's size
    dimension: FLOP for a compute-bound kind, bytes for a memory-bound one (T27-D2). A
    compute-bound curve at an integer precision is refused, since its sizes would be
    integer ops, which no unit counts yet (T27-D6). How to read between points is the
    performance model's choice (T8-D8).
    """

    op: OpKind
    precision: Precision
    size_unit: Unit
    points: tuple[EfficiencyPoint, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        wanted = self.op.size_dimension
        if self.size_unit.dimension is not wanted:
            raise ValueError(
                f"a {self.op} curve is sized in {wanted}, not {self.size_unit.dimension} "
                f"({self.size_unit.value!r})"
            )
        if wanted is Dimension.COMPUTE and self.precision.is_integer:
            raise ValueError(
                f"a {self.op} curve at {self.precision} would count integer ops, not FLOP"
            )
        sizes = [p.size for p in self.points]
        if any(a >= b for a, b in itertools.pairwise(sizes)):
            raise ValueError("efficiency points must have strictly increasing sizes")
        return self


class Calibration(Contract):
    """Per-op efficiency curves for one accelerator (PRD §6.2), with their source.

    Measured when calibration runs on the host produced it; Assumed when it is a catalogue
    curve or user input (PRD §4.5, T27-D1). The label is required. Each
    (op, precision) has at most one curve (T8-D8).
    """

    accelerator: NonBlank
    provenance: Literal[Provenance.MEASURED, Provenance.ASSUMED]
    source: NonBlank
    curves: tuple[EfficiencyCurve, ...] = ()

    @model_validator(mode="after")
    def _unique(self) -> Self:
        keys = [(c.op, c.precision) for c in self.curves]
        if len(set(keys)) != len(keys):
            raise ValueError("an (op, precision) pair has more than one curve")
        return self

    def curve(self, op: OpKind, precision: Precision) -> EfficiencyCurve | None:
        """The curve for ``op`` at ``precision``, or None if the calibration has none."""
        return next((c for c in self.curves if (c.op, c.precision) == (op, precision)), None)
