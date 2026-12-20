import pytest
from pydantic import ValidationError

from orrery.common import (
    AcceleratorSpec,
    ClusterSpec,
    Component,
    ComponentReliability,
    FailureSpec,
    LinkSpec,
    NetworkTier,
    NodeSpec,
    PeakCompute,
    Placement,
    Precision,
    Provenance,
    StorageSpec,
    Unit,
    Value,
    check_round_trip,
    fixtures,
)


def _v(magnitude: float, unit: Unit) -> Value:
    return Value(magnitude=magnitude, unit=unit, provenance=Provenance.ASSUMED)


def _accelerator(**fields: object) -> AcceleratorSpec:
    base: dict[str, object] = {
        "name": "gpu",
        "memory": _v(80, Unit.GB),
        "memory_bandwidth": _v(3, Unit.TB_PER_S),
        "peak_compute": (PeakCompute(precision=Precision.BF16, rate=_v(900, Unit.TFLOP_PER_S)),),
    }
    return AcceleratorSpec(**{**base, **fields})  # pyright: ignore[reportArgumentType]


def _link() -> LinkSpec:
    return LinkSpec(name="link", bandwidth=_v(50, Unit.GB_PER_S), latency=_v(2, Unit.US))


def _cluster(node_count: int, *tiers: NetworkTier) -> ClusterSpec:
    return ClusterSpec(
        name="c",
        node=fixtures.dgx_h100_node(),
        node_count=node_count,
        tiers=tiers,
        storage=StorageSpec(
            name="fs",
            capacity=_v(1, Unit.PB),
            read_bandwidth=_v(1, Unit.TB_PER_S),
            write_bandwidth=_v(1, Unit.TB_PER_S),
        ),
    )


def test_an_accelerator_gives_its_peak_by_precision() -> None:
    h100 = fixtures.h100_accelerator()
    peak = h100.peak(Precision.BF16)
    assert peak is not None
    assert peak.to(Unit.FLOP_PER_S).magnitude == pytest.approx(989.5e12)
    assert h100.peak(Precision.FP4) is None


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"memory": _v(80, Unit.GB_PER_S)}, "memory must measure data"),
        ({"memory_bandwidth": _v(3, Unit.TB)}, "memory bandwidth must measure data_rate"),
        ({"memory": _v(0, Unit.GB)}, "memory must be positive"),
        ({"peak_compute": ()}, "peak_compute"),
        (
            {
                "peak_compute": (
                    PeakCompute(precision=Precision.BF16, rate=_v(1, Unit.TFLOP_PER_S)),
                    PeakCompute(precision=Precision.BF16, rate=_v(2, Unit.TFLOP_PER_S)),
                )
            },
            "appears more than once",
        ),
    ],
)
def test_an_inconsistent_accelerator_is_refused(fields: dict[str, object], problem: str) -> None:
    with pytest.raises(ValidationError, match=problem):
        _accelerator(**fields)


def test_a_peak_must_be_a_compute_rate() -> None:
    with pytest.raises(ValidationError, match="peak compute must measure compute_rate"):
        PeakCompute(precision=Precision.FP8, rate=_v(1, Unit.TFLOP))


def test_an_int8_peak_is_integer_ops_per_second_and_a_float_peak_is_not() -> None:
    int8 = PeakCompute(precision=Precision.INT8, rate=_v(1979, Unit.TOP_PER_S))
    assert int8.rate.to(Unit.OP_PER_S).magnitude == pytest.approx(1.979e15)
    with pytest.raises(ValidationError, match="int8 peak compute must measure op_rate"):
        PeakCompute(precision=Precision.INT8, rate=_v(1979, Unit.TFLOP_PER_S))
    with pytest.raises(ValidationError, match="fp8 peak compute must measure compute_rate"):
        PeakCompute(precision=Precision.FP8, rate=_v(1979, Unit.TOP_PER_S))


@pytest.mark.parametrize(
    ("bandwidth", "latency", "problem"),
    [
        (_v(50, Unit.GB), _v(2, Unit.US), "link bandwidth must measure data_rate"),
        (_v(50, Unit.GB_PER_S), _v(2, Unit.GB), "link latency must measure time"),
        (_v(50, Unit.GB_PER_S), _v(-1, Unit.US), "link latency must be positive"),
    ],
)
def test_an_inconsistent_link_is_refused(bandwidth: Value, latency: Value, problem: str) -> None:
    with pytest.raises(ValidationError, match=problem):
        LinkSpec(name="l", bandwidth=bandwidth, latency=latency)


def test_a_node_with_several_accelerators_needs_a_link_between_them() -> None:
    with pytest.raises(ValidationError, match="needs an intra-node link"):
        NodeSpec(
            name="n",
            accelerator=_accelerator(),
            accelerators_per_node=2,
            host_memory=_v(1, Unit.TB),
        )
    single = NodeSpec(
        name="n", accelerator=_accelerator(), accelerators_per_node=1, host_memory=_v(1, Unit.TB)
    )
    assert single.intra_node_link is None


def test_a_network_tier_joins_at_least_two_groups_and_is_not_undersubscribed() -> None:
    with pytest.raises(ValidationError, match="group_size"):
        NetworkTier(name="t", group_size=1, link=_link())
    with pytest.raises(ValidationError, match="oversubscription"):
        NetworkTier(name="t", group_size=2, link=_link(), oversubscription=0.5)
    with pytest.raises(ValidationError, match="finite"):
        NetworkTier(name="t", group_size=2, link=_link(), oversubscription=float("inf"))


@pytest.mark.parametrize("field", ["capacity", "read_bandwidth", "write_bandwidth"])
def test_storage_numbers_must_measure_the_right_thing(field: str) -> None:
    fields = {
        "name": "fs",
        "capacity": _v(1, Unit.PB),
        "read_bandwidth": _v(1, Unit.TB_PER_S),
        "write_bandwidth": _v(1, Unit.TB_PER_S),
        field: _v(1, Unit.S),
    }
    with pytest.raises(ValidationError, match=r"storage \w+( \w+)? must measure"):
        StorageSpec(**fields)  # pyright: ignore[reportArgumentType]


def test_failure_rates_are_times_and_one_per_component() -> None:
    with pytest.raises(ValidationError, match="MTBF must measure time"):
        ComponentReliability(component=Component.NODE, mtbf=_v(1, Unit.GB))
    node = ComponentReliability(component=Component.NODE, mtbf=_v(1, Unit.H))
    with pytest.raises(ValidationError, match="appears more than once"):
        FailureSpec(components=(node, node))


def test_a_cluster_counts_its_accelerators() -> None:
    assert fixtures.multi_rack_cluster().accelerator_count == 16 * 8
    assert fixtures.desktop_cluster().accelerator_count == 1


def test_the_tiers_must_hold_every_node() -> None:
    rack = NetworkTier(name="rack", group_size=4, link=_link())
    spine = NetworkTier(name="spine", group_size=2, link=_link())
    assert _cluster(8, rack, spine).node_count == 8
    assert _cluster(5, rack, spine).node_count == 5  # a partly filled spine
    with pytest.raises(ValidationError, match="hold 8 nodes, fewer than 9"):
        _cluster(9, rack, spine)
    with pytest.raises(ValidationError, match="hold 1 nodes, fewer than 2"):
        _cluster(2)
    with pytest.raises(
        ValidationError, match="tiers below 'spine' already hold the cluster's 4 nodes"
    ):
        _cluster(4, rack, spine)
    with pytest.raises(
        ValidationError, match="tiers below 'rack' already hold the cluster's 1 nodes"
    ):
        _cluster(1, rack)
    with pytest.raises(ValidationError, match="tier name appears more than once"):
        _cluster(8, rack, NetworkTier(name="rack", group_size=2, link=_link()))


def test_a_placement_on_a_cluster_is_checked_against_it() -> None:
    cluster = fixtures.multi_rack_cluster()
    placement = cluster.placement((0, 1, 4, 15), accelerators_per_node=8)
    assert placement.accelerator_count == 32
    check_round_trip(placement)
    with pytest.raises(ValueError, match="node 16 is outside 16 nodes"):
        cluster.placement((0, 16), accelerators_per_node=8)
    with pytest.raises(ValueError, match="9 accelerators per node, but nodes have 8"):
        cluster.placement((0,), accelerators_per_node=9)
    with pytest.raises(ValueError, match="placement is on 'elsewhere'"):
        cluster.check(Placement(cluster="elsewhere", nodes=(0,), accelerators_per_node=1))


@pytest.mark.parametrize("nodes", [(), (1, 1), (2, 1), (-1, 0)])
def test_placement_nodes_are_distinct_sorted_and_non_negative(nodes: tuple[int, ...]) -> None:
    with pytest.raises(ValidationError, match="nodes"):
        Placement(cluster="c", nodes=nodes, accelerators_per_node=1)


def test_a_node_host_memory_must_be_data() -> None:
    with pytest.raises(ValidationError, match="host memory must measure data"):
        NodeSpec(
            name="n",
            accelerator=_accelerator(),
            accelerators_per_node=1,
            host_memory=_v(1, Unit.TB_PER_S),
        )
