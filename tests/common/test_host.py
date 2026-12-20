import pytest
from pydantic import ValidationError

from orrery.common import (
    Calibration,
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


def _point(flop: float, efficiency: float = 0.5) -> EfficiencyPoint:
    return EfficiencyPoint(flop=flop, efficiency=efficiency)


def _curve(op: OpKind = OpKind.GEMM, precision: Precision = Precision.BF16) -> EfficiencyCurve:
    return EfficiencyCurve(op=op, precision=precision, points=(_point(1e6),))


def test_a_cpu_only_host_has_no_accelerator() -> None:
    host = HostProfile(cpu="cpu", cpu_cores=4, memory=_v(16, Unit.GB), os="Linux")
    assert host.accelerator is None
    check_round_trip(host)


def test_the_reference_host_profile_round_trips() -> None:
    host = fixtures.reference_host_profile()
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
    ("flop", "efficiency", "problem"),
    [
        (0, 0.5, "greater than 0"),
        (float("inf"), 0.5, "finite"),
        (1, 0, "greater than 0"),
        (1, 1.1, "less than or equal to 1"),
    ],
)
def test_an_efficiency_point_is_a_positive_size_and_a_fraction_of_peak(
    flop: float, efficiency: float, problem: str
) -> None:
    with pytest.raises(ValidationError, match=problem):
        EfficiencyPoint(flop=flop, efficiency=efficiency)


def test_an_op_may_run_at_full_peak() -> None:
    assert EfficiencyPoint(flop=1e12, efficiency=1.0).efficiency == 1.0


def test_a_curve_has_at_least_one_point() -> None:
    with pytest.raises(ValidationError, match="points"):
        EfficiencyCurve(op=OpKind.GEMM, precision=Precision.BF16, points=())


@pytest.mark.parametrize("sizes", [(1e6, 1e6), (1e9, 1e6)])
def test_curve_sizes_strictly_increase(sizes: tuple[float, float]) -> None:
    with pytest.raises(ValidationError, match="strictly increasing"):
        EfficiencyCurve(
            op=OpKind.GEMM, precision=Precision.BF16, points=tuple(_point(s) for s in sizes)
        )


def test_a_calibration_gives_one_curve_per_op_and_precision() -> None:
    calibration = Calibration(
        accelerator="gpu",
        source="bench",
        curves=(
            EfficiencyCurve(
                op=OpKind.GEMM,
                precision=Precision.BF16,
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
        Calibration(
            accelerator="gpu",
            provenance=Provenance.MEASURED,
            source="bench",
            curves=(_curve(), _curve()),
        )


@pytest.mark.parametrize(
    "provenance", [Provenance.ASSUMED, Provenance.MODELED, Provenance.EXTRAPOLATED]
)
def test_a_calibration_is_measured(provenance: Provenance) -> None:
    assert Calibration(accelerator="gpu", source="bench").provenance is Provenance.MEASURED
    with pytest.raises(ValidationError, match="provenance"):
        Calibration(accelerator="gpu", provenance=provenance, source="bench")  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("field", ["accelerator", "source"])
def test_a_calibration_names_its_accelerator_and_source(field: str) -> None:
    fields = {"accelerator": "gpu", "source": "bench", field: ""}
    with pytest.raises(ValidationError, match=field):
        Calibration(**fields)  # pyright: ignore[reportArgumentType]
