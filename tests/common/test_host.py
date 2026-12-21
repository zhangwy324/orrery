import pytest
from pydantic import ValidationError

from orrery.common import (
    Calibration,
    Dimension,
    EfficiencyCurve,
    EfficiencyPoint,
    HostAccelerator,
    HostProfile,
    OpKind,
    PeakCompute,
    Precision,
    Provenance,
    Unit,
    Value,
    check_round_trip,
    fixtures,
)


def _v(magnitude: float, unit: Unit) -> Value:
    return Value(magnitude=magnitude, unit=unit, provenance=Provenance.MEASURED)


def _gpu(**fields: object) -> HostAccelerator:
    base: dict[str, object] = {
        "name": "gpu",
        "memory": _v(8, Unit.GB),
        "precisions": (Precision.FP32, Precision.BF16),
    }
    return HostAccelerator(**{**base, **fields})  # pyright: ignore[reportArgumentType]


def _point(size: float, efficiency: float = 0.5) -> EfficiencyPoint:
    return EfficiencyPoint(size=size, efficiency=efficiency)


def _unit(op: OpKind) -> Unit:
    return Unit.FLOP if op in (OpKind.GEMM, OpKind.ATTENTION) else Unit.B


def _curve(op: OpKind = OpKind.GEMM, precision: Precision = Precision.BF16) -> EfficiencyCurve:
    return EfficiencyCurve(op=op, precision=precision, size_unit=_unit(op), points=(_point(1e6),))


def _calibration(**fields: object) -> Calibration:
    base: dict[str, object] = {
        "accelerator": "gpu",
        "provenance": Provenance.MEASURED,
        "source": "bench",
    }
    return Calibration(**{**base, **fields})  # pyright: ignore[reportArgumentType]


def test_a_cpu_only_host_has_no_accelerator() -> None:
    host = HostProfile(cpu="cpu", cpu_cores=4, memory=_v(16, Unit.GB), os="Linux")
    assert host.accelerator is None
    check_round_trip(host)


def test_the_desktop_host_profile_round_trips() -> None:
    host = fixtures.desktop_host_profile()
    assert host.accelerator is not None
    assert host.accelerator.compute_capability == (12, 0)
    assert Precision.FP4 in host.accelerator.precisions
    check_round_trip(host)


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"memory": _v(8, Unit.GB_PER_S)}, "accelerator memory must measure data"),
        ({"memory_bandwidth": _v(8, Unit.GB)}, "memory bandwidth must measure data_rate"),
        ({"precisions": ()}, "precisions"),
        ({"precisions": (Precision.FP32, Precision.FP32)}, "a precision appears more than once"),
        (
            {"peak_compute": (PeakCompute(precision=Precision.FP8, rate=_v(1, Unit.TFLOP_PER_S)),)},
            "unsupported precisions",
        ),
        ({"compute_capability": (-1, 0)}, "compute_capability"),
        ({"compute_capability": (12, -1)}, "compute_capability"),
        ({"name": ""}, "name"),
        (
            {
                "peak_compute": (
                    PeakCompute(precision=Precision.BF16, rate=_v(1, Unit.TFLOP_PER_S)),
                    PeakCompute(precision=Precision.BF16, rate=_v(2, Unit.TFLOP_PER_S)),
                )
            },
            "appears more than once in peak compute",
        ),
    ],
)
def test_an_inconsistent_host_accelerator_is_refused(
    fields: dict[str, object], problem: str
) -> None:
    with pytest.raises(ValidationError, match=problem):
        _gpu(**fields)


def test_a_host_accelerator_may_list_peaks_for_its_precisions() -> None:
    peak = PeakCompute(precision=Precision.BF16, rate=_v(50, Unit.TFLOP_PER_S))
    assert _gpu(peak_compute=(peak,)).peak_compute == (peak,)


@pytest.mark.parametrize(("field", "value"), [("cpu", ""), ("os", ""), ("cpu_cores", 0)])
def test_a_host_profile_names_its_cpu_and_os_and_has_a_core(field: str, value: object) -> None:
    fields: dict[str, object] = {"cpu": "cpu", "cpu_cores": 4, "memory": _v(16, Unit.GB)}
    fields["os"] = "Linux"
    with pytest.raises(ValidationError, match=field):
        HostProfile(**{**fields, field: value})  # pyright: ignore[reportArgumentType]


def test_host_memory_must_be_data() -> None:
    with pytest.raises(ValidationError, match="host memory must measure data"):
        HostProfile(cpu="cpu", cpu_cores=4, memory=_v(16, Unit.S), os="Linux")


@pytest.mark.parametrize(
    ("size", "efficiency", "problem"),
    [
        (0, 0.5, "greater than 0"),
        (float("inf"), 0.5, "finite"),
        (1, 0, "greater than 0"),
        (1, 1.1, "less than or equal to 1"),
    ],
)
def test_an_efficiency_point_is_a_positive_size_and_a_fraction_of_peak(
    size: float, efficiency: float, problem: str
) -> None:
    with pytest.raises(ValidationError, match=problem):
        EfficiencyPoint(size=size, efficiency=efficiency)


def test_an_op_may_run_at_full_peak() -> None:
    assert EfficiencyPoint(size=1e12, efficiency=1.0).efficiency == 1.0


def test_a_curve_has_at_least_one_point() -> None:
    with pytest.raises(ValidationError, match="points"):
        EfficiencyCurve(op=OpKind.GEMM, precision=Precision.BF16, size_unit=Unit.FLOP, points=())


@pytest.mark.parametrize("sizes", [(1e6, 1e6), (1e9, 1e6)])
def test_curve_sizes_strictly_increase(sizes: tuple[float, float]) -> None:
    with pytest.raises(ValidationError, match="strictly increasing"):
        EfficiencyCurve(
            op=OpKind.GEMM,
            precision=Precision.BF16,
            size_unit=Unit.FLOP,
            points=tuple(_point(s) for s in sizes),
        )


@pytest.mark.parametrize(
    ("op", "dimension"),
    [
        (OpKind.GEMM, Dimension.COMPUTE),
        (OpKind.ATTENTION, Dimension.COMPUTE),
        (OpKind.ELEMENTWISE, Dimension.DATA),
        (OpKind.NORM, Dimension.DATA),
        (OpKind.REDUCTION, Dimension.DATA),
        (OpKind.MEMCPY, Dimension.DATA),
    ],
)
def test_compute_bound_ops_are_sized_in_flop_and_memory_bound_ones_in_bytes(
    op: OpKind, dimension: Dimension
) -> None:
    assert op.size_dimension is dimension
    right = Unit.GFLOP if dimension is Dimension.COMPUTE else Unit.MIB
    wrong = Unit.B if dimension is Dimension.COMPUTE else Unit.FLOP
    curve = EfficiencyCurve(op=op, precision=Precision.BF16, size_unit=right, points=(_point(1),))
    check_round_trip(curve)
    with pytest.raises(ValidationError, match=f"a {op} curve is sized in {dimension}"):
        EfficiencyCurve(op=op, precision=Precision.BF16, size_unit=wrong, points=(_point(1),))


@pytest.mark.parametrize("op", [OpKind.GEMM, OpKind.ATTENTION])
def test_a_compute_bound_curve_is_not_at_an_integer_precision(op: OpKind) -> None:
    with pytest.raises(ValidationError, match="would count integer ops"):
        EfficiencyCurve(op=op, precision=Precision.INT8, size_unit=Unit.FLOP, points=(_point(1),))


def test_a_memory_bound_curve_may_be_at_an_integer_precision() -> None:
    curve = EfficiencyCurve(
        op=OpKind.MEMCPY, precision=Precision.INT8, size_unit=Unit.B, points=(_point(1),)
    )
    assert curve.precision is Precision.INT8


def test_a_curve_size_unit_must_be_a_size() -> None:
    with pytest.raises(ValidationError, match="not time"):
        EfficiencyCurve(
            op=OpKind.GEMM, precision=Precision.BF16, size_unit=Unit.S, points=(_point(1),)
        )


def test_a_calibration_gives_one_curve_per_op_and_precision() -> None:
    calibration = _calibration(
        curves=(
            EfficiencyCurve(
                op=OpKind.GEMM,
                precision=Precision.BF16,
                size_unit=Unit.FLOP,
                points=(_point(1e6, 0.05), _point(1e9, 0.45), _point(1e12, 0.8)),
            ),
            _curve(OpKind.ELEMENTWISE),
        ),
    )
    gemm = calibration.curve(OpKind.GEMM, Precision.BF16)
    assert gemm is not None
    assert [p.efficiency for p in gemm.points] == [0.05, 0.45, 0.8]
    assert calibration.curve(OpKind.GEMM, Precision.FP8) is None
    assert calibration.curve(OpKind.ATTENTION, Precision.BF16) is None
    check_round_trip(calibration)
    with pytest.raises(ValidationError, match="more than one curve"):
        _calibration(curves=(_curve(), _curve()))


@pytest.mark.parametrize("provenance", [Provenance.MEASURED, Provenance.ASSUMED])
def test_a_calibration_is_measured_on_the_host_or_assumed_from_a_catalogue(
    provenance: Provenance,
) -> None:
    calibration = _calibration(provenance=provenance)
    assert calibration.provenance is provenance
    check_round_trip(calibration)


@pytest.mark.parametrize("provenance", [Provenance.MODELED, Provenance.EXTRAPOLATED])
def test_a_calibration_is_never_modeled_or_extrapolated(provenance: Provenance) -> None:
    with pytest.raises(ValidationError, match="provenance"):
        _calibration(provenance=provenance)


def test_a_calibration_states_its_provenance() -> None:
    with pytest.raises(ValidationError, match="provenance"):
        Calibration(accelerator="gpu", source="bench")  # pyright: ignore[reportCallIssue]


def test_the_calibration_fixture_is_assumed_for_the_fixture_accelerator() -> None:
    calibration = fixtures.h100_calibration()
    assert calibration.provenance is Provenance.ASSUMED
    assert calibration.accelerator == fixtures.h100_accelerator().name
    for op in OpKind:
        curve = calibration.curve(op, Precision.BF16)
        assert curve is not None
        assert curve.size_unit.dimension is op.size_dimension
    assert calibration.curve(OpKind.GEMM, Precision.FP8) is not None


@pytest.mark.parametrize("field", ["accelerator", "source"])
def test_a_calibration_names_its_accelerator_and_source(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        _calibration(**{field: ""})
