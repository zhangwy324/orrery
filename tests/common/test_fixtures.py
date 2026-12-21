from collections.abc import Callable
from typing import cast

import pytest
from pydantic import BaseModel

from orrery.common import (
    ClusterSpec,
    Contract,
    FrozenJson,
    FrozenMap,
    HuggingFaceModel,
    Precision,
    Provenance,
    Unit,
    Value,
    check_round_trip,
    fixtures,
)

_MODELS: list[Callable[[], HuggingFaceModel]] = [
    fixtures.tiny_dense_model,
    fixtures.large_dense_model,
    fixtures.moe_model,
]


_CLUSTERS: list[Callable[[], ClusterSpec]] = [
    fixtures.desktop_cluster,
    fixtures.one_node_cluster,
    fixtures.multi_rack_cluster,
]
_ALL: list[Callable[[], Contract]] = [
    *_MODELS,
    *_CLUSTERS,
    fixtures.h100_accelerator,
    fixtures.dgx_h100_node,
    fixtures.desktop_host_profile,
    fixtures.h100_calibration,
    fixtures.large_dense_placement,
    fixtures.large_dense_step_cost,
    fixtures.large_dense_run_estimate,
    fixtures.large_dense_memory_report,
    fixtures.large_dense_checkpoint_cost,
    fixtures.large_dense_serving_layout,
    fixtures.decode_batch_state,
    fixtures.large_dense_serving_iteration_cost,
    fixtures.large_dense_serving_memory,
    fixtures.large_dense_preset,
    fixtures.gpu_utilization_sample,
    fixtures.time_to_first_token_sample,
    fixtures.measured_time_to_first_token_sample,
    fixtures.tiny_dense_run_record,
]


@pytest.mark.parametrize("make", _ALL)
def test_every_fixture_passes_conformance(make: Callable[[], Contract]) -> None:
    check_round_trip(make())


@pytest.mark.parametrize("make", _ALL)
def test_each_call_returns_a_fresh_equal_fixture(make: Callable[[], Contract]) -> None:
    a, b = make(), make()
    assert a == b
    assert a is not b


def _config(model: HuggingFaceModel) -> FrozenMap[FrozenJson]:
    assert isinstance(model.config, FrozenMap)
    return model.config


def test_the_model_fixtures_span_tiny_dense_large_dense_and_moe() -> None:
    tiny = _config(fixtures.tiny_dense_model())
    large = _config(fixtures.large_dense_model())
    moe = _config(fixtures.moe_model())
    assert tiny["hidden_size"] == 256
    shape = ("hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads")
    shape += ("num_key_value_heads", "vocab_size", "max_position_embeddings", "rope_theta")
    assert tuple(large[k] for k in shape) == (8192, 28672, 80, 64, 8, 128256, 8192, 500000.0)
    assert tuple(moe[k] for k in shape) == (4096, 14336, 32, 32, 8, 32000, 32768, 1000000.0)
    assert (moe["num_local_experts"], moe["num_experts_per_tok"]) == (8, 2)
    assert "num_local_experts" not in tiny
    assert "num_local_experts" not in large


def test_the_cluster_fixtures_span_one_host_one_node_and_several_racks() -> None:
    host, node, racks = (make() for make in _CLUSTERS)
    assert (host.node_count, host.accelerator_count, host.tiers) == (1, 1, ())
    assert (node.node_count, node.accelerator_count, node.tiers) == (1, 8, ())
    assert (racks.node_count, len(racks.tiers)) == (16, 2)


def _values(node: object) -> list[Value]:
    if isinstance(node, Value):
        return [node]
    if isinstance(node, BaseModel):
        return [v for name in type(node).model_fields for v in _values(getattr(node, name))]
    if isinstance(node, tuple):
        return [v for item in cast(tuple[object, ...], node) for v in _values(item)]
    return []


@pytest.mark.parametrize("make", _CLUSTERS)
def test_every_fixture_hardware_number_is_assumed_with_a_source_and_formula(
    make: Callable[[], ClusterSpec],
) -> None:
    values = _values(make())
    assert len(values) >= 7
    for value in values:
        assert value.provenance is Provenance.ASSUMED
        assert value.derivation is not None
        assert value.derivation.source
        assert value.derivation.formula


def test_the_desktop_host_profile_describes_the_wsl2_reference_host() -> None:
    host = fixtures.desktop_host_profile()
    assert host.os.startswith("Linux-")
    assert "-WSL2-" in host.os


def test_the_desktop_host_counts_logical_cpus_not_physical_cores() -> None:
    host = fixtures.desktop_host_profile()
    physical_cores, threads_per_core = 8, 2  # the Ryzen 7 9700X, as lscpu reports it
    assert f"{physical_cores}-Core" in host.cpu
    assert host.cpu_cores == physical_cores * threads_per_core


def test_the_desktop_host_memory_is_the_measured_share_wsl_gives_the_distro() -> None:
    memory = fixtures.desktop_host_profile().memory
    pc_memory = fixtures.desktop_cluster().node.host_memory.to(Unit.GIB).magnitude
    assert memory.provenance is Provenance.MEASURED
    assert memory.derivation is not None
    assert memory.derivation.source is not None
    assert "WSL2" in memory.derivation.source
    assert "MemTotal" in memory.derivation.formula
    assert 15 < memory.to(Unit.GIB).magnitude < pc_memory / 2


def test_the_desktop_gpu_has_a_cited_peak_for_each_precision_the_host_runs() -> None:
    gpu = fixtures.desktop_cluster().node.accelerator
    host = fixtures.desktop_host_profile().accelerator
    assert host is not None
    assert len(host.precisions) == 7
    for precision in host.precisions:
        peak = gpu.peak(precision)
        assert peak is not None, precision
        assert peak.provenance is Provenance.ASSUMED
        assert peak.derivation is not None
        assert peak.derivation.source is not None
        assert "NVIDIA" in peak.derivation.source
        assert peak.derivation.formula


def test_the_desktop_tensor_peaks_scale_the_blackwell_rates_per_sm() -> None:
    gpu = fixtures.desktop_cluster().node.accelerator
    expected = {
        Precision.TF32: 19.2,
        Precision.BF16: 38.4,
        Precision.FP16: 38.4,
        Precision.FP8: 76.8,
        Precision.FP4: 307.2,
    }
    for precision, tflops in expected.items():
        peak = gpu.peak(precision)
        assert peak is not None, precision
        assert peak.to(Unit.TFLOP_PER_S).magnitude == pytest.approx(tflops), precision
    int8 = gpu.peak(Precision.INT8)
    assert int8 is not None
    # 2048 INT8 ops per SM per cycle: the RTX 5070's 246.9 dense TOPS / (48 SMs * 2.512 GHz).
    assert (int8.unit, int8.magnitude) == (Unit.TOP_PER_S, pytest.approx(153.6))
    assert int8.derivation is not None and int8.derivation.source is not None
    assert int8.derivation.formula.startswith("cuda_cores / 128 * op_per_sm_cycle *")
    assert "INT8 246.9 TOPS dense" in int8.derivation.source


def test_fixture_numbers_follow_their_datasheets() -> None:
    h100 = fixtures.h100_accelerator()
    assert h100.memory.to(Unit.B).magnitude == 80 * 2**30
    bf16 = h100.peak(Precision.BF16)
    assert bf16 is not None and bf16.derivation is not None
    assert (bf16.magnitude, bf16.derivation.formula) == (989.5, "with_sparsity / 2")
    fp32 = h100.peak(Precision.FP32)
    assert fp32 is not None and fp32.derivation is not None
    assert (fp32.magnitude, fp32.derivation.formula) == (67, "datasheet value")
    int8 = h100.peak(Precision.INT8)
    assert int8 is not None and int8.derivation is not None
    assert (int8.unit, int8.magnitude) == (Unit.TOP_PER_S, 1979)
    assert int8.derivation.formula == "with_sparsity / 2"
    assert int8.derivation.source is not None
    assert "3958 TOP/s with sparsity" in int8.derivation.source
    host = fixtures.desktop_cluster().node.accelerator
    assert host.memory_bandwidth.to(Unit.GB_PER_S).magnitude == 448
    host_fp32 = host.peak(Precision.FP32)
    assert host_fp32 is not None
    assert host_fp32.magnitude == pytest.approx(19.2)
    host_fp4 = host.peak(Precision.FP4)
    assert host_fp4 is not None
    # NVIDIA's 614 AI TOPS for the RTX 5060 is the FP4 rate with sparsity, twice the dense.
    assert host_fp4.magnitude * 2 == pytest.approx(614, abs=0.5)
    mtbf = fixtures.one_node_cluster().failures.components[0].mtbf
    assert mtbf.derivation is not None
    assert mtbf.derivation.formula == "illustrative"
