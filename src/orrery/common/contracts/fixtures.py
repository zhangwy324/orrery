"""Shared example contracts: the inputs every box's tests build on.

Each function builds a fresh instance. Published model shapes name the config they copy;
published hardware numbers cite their source, and the rest are labelled illustrative. All
hardware numbers are Assumed Values, and so is the calibration, except the host profile's
memory, which was Measured on the reference host. The cost outputs are the
fake performance model's (``FakePerformanceModel``) on the preset, so they are Modeled.
The metric samples are illustrative, one of each provenance a serving metric carries.
The real jobs, the eval result and the model versions are illustrative; the datasets' ids
and licences are as published on the Hugging Face Hub (FineWeb-Edu ODC-By 1.0, WikiText
CC BY-SA 3.0).
"""

import math

from orrery.common.contracts.cost import (
    CheckpointCost,
    MemoryReport,
    RunEstimate,
    ServingIterationCost,
    ServingMemory,
    StepCost,
)
from orrery.common.contracts.events import (
    EventLog,
    FailureCause,
    JobAccounting,
    JobCheckpointed,
    JobEnded,
    JobFailed,
    JobRestarted,
    JobStarted,
    JobState,
    JobSubmitted,
    NodeDrained,
    NodeFailed,
    NodeResumed,
)
from orrery.common.contracts.execution import (
    CheckpointRef,
    DataRecord,
    DatasetSource,
    EvalJob,
    EvalResult,
    HfDatasetId,
    Hyperparameters,
    ServingJob,
    ServingRequest,
    TrainingJob,
)
from orrery.common.contracts.fake import FakePerformanceModel, fake_parameter_count
from orrery.common.contracts.hardware import (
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
    StorageSpec,
)
from orrery.common.contracts.host import (
    Calibration,
    EfficiencyCurve,
    EfficiencyPoint,
    HostAccelerator,
    HostProfile,
    OpKind,
)
from orrery.common.contracts.metrics import MetricSample
from orrery.common.contracts.preset import Preset
from orrery.common.contracts.registry import (
    Bound,
    GateResult,
    Lineage,
    ModelName,
    ModelVersion,
    Stage,
    StageChange,
)
from orrery.common.contracts.request import (
    DEFAULT_TOKENS_PER_PARAMETER,
    Conflict,
    Estimate,
    EvalJobRequest,
    Fidelity,
    Infeasible,
    JobRequest,
    Origin,
    ProxyRule,
    ResolvedEvalJob,
    ResolvedJob,
    ResolvedServingJob,
    ResolvedTrainingJob,
    Resources,
    RuleApplication,
    ServingJobRequest,
    TrainingJobRequest,
    TrainingProxyRequest,
    TrainingTarget,
    TrainingTargetRequest,
    proxy_tokens,
)
from orrery.common.contracts.runrecord import RunRecord, SoftwareVersions
from orrery.common.contracts.standard_metrics import GPU_UTILIZATION, TIME_TO_FIRST_TOKEN
from orrery.common.contracts.workload import (
    BatchState,
    HfModelId,
    HuggingFaceModel,
    ModelSpec,
    ParallelPlan,
    Precision,
    SequenceState,
    ServingLayout,
)
from orrery.common.core import (
    Derivation,
    FrozenMap,
    JobId,
    Provenance,
    RunId,
    Unit,
    Value,
    VirtualTime,
    convert,
    freeze_json,
)


def tiny_dense_model() -> HuggingFaceModel:
    """A Llama-style dense model, small enough to train on any host.

    The fake performance model counts about 20.6M parameters: it ignores
    ``tie_word_embeddings`` and counts the output head apart from the embedding, which
    tied would make about 12.4M.
    """
    return HuggingFaceModel(
        config=freeze_json(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 256,
                "intermediate_size": 1024,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "vocab_size": 32000,
                "max_position_embeddings": 1024,
                "rms_norm_eps": 1e-05,
                "rope_theta": 10000.0,
                "tie_word_embeddings": True,
            }
        )
    )


def large_dense_model() -> HuggingFaceModel:
    """A 70B dense model, shaped as Meta-Llama-3-70B's published ``config.json``."""
    return HuggingFaceModel(
        config=freeze_json(
            {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "hidden_size": 8192,
                "intermediate_size": 28672,
                "num_hidden_layers": 80,
                "num_attention_heads": 64,
                "num_key_value_heads": 8,
                "vocab_size": 128256,
                "max_position_embeddings": 8192,
                "rms_norm_eps": 1e-05,
                "rope_theta": 500000.0,
                "tie_word_embeddings": False,
            }
        )
    )


def moe_model() -> HuggingFaceModel:
    """A mixture-of-experts model, shaped as Mixtral-8x7B-v0.1's published ``config.json``:
    8 experts, 2 per token."""
    return HuggingFaceModel(
        config=freeze_json(
            {
                "model_type": "mixtral",
                "architectures": ["MixtralForCausalLM"],
                "hidden_size": 4096,
                "intermediate_size": 14336,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "num_local_experts": 8,
                "num_experts_per_tok": 2,
                "vocab_size": 32000,
                "max_position_embeddings": 32768,
                "rms_norm_eps": 1e-05,
                "rope_theta": 1000000.0,
                "tie_word_embeddings": False,
            }
        )
    )


def _assumed(magnitude: float, unit: Unit, source: str, formula: str = "datasheet value") -> Value:
    return Value(
        magnitude=magnitude,
        unit=unit,
        provenance=Provenance.ASSUMED,
        derivation=Derivation(formula=formula, source=source),
    )


_ILLUSTRATIVE = "illustrative test value, no published source"


def _illustrative(magnitude: float, unit: Unit) -> Value:
    return _assumed(magnitude, unit, _ILLUSTRATIVE, formula="illustrative")


_H100 = "NVIDIA H100 Tensor Core GPU datasheet, SXM5"
_DGX = "NVIDIA DGX H100 datasheet"
# Memory sizes on datasheets ("80GB") are binary: the parts are 2^n bits (T8-D28).
_BINARY = "size, read as binary"


def _h100_dense(with_sparsity: float, unit: Unit = Unit.TFLOP_PER_S) -> Value:
    return _assumed(
        with_sparsity / 2,
        unit,
        f"{_H100}: {with_sparsity:g} {unit.value} with sparsity",
        formula="with_sparsity / 2",
    )


def h100_accelerator() -> AcceleratorSpec:
    """An H100 SXM5: 80 GiB of HBM3 at 3.35 TB/s, dense peaks per precision."""
    return AcceleratorSpec(
        name="H100-SXM5",
        memory=_assumed(80, Unit.GIB, _H100, formula=_BINARY),
        memory_bandwidth=_assumed(3.35, Unit.TB_PER_S, _H100),
        peak_compute=(
            PeakCompute(precision=Precision.FP32, rate=_assumed(67, Unit.TFLOP_PER_S, _H100)),
            PeakCompute(precision=Precision.TF32, rate=_h100_dense(989)),
            PeakCompute(precision=Precision.BF16, rate=_h100_dense(1979)),
            PeakCompute(precision=Precision.FP16, rate=_h100_dense(1979)),
            PeakCompute(precision=Precision.FP8, rate=_h100_dense(3958)),
            PeakCompute(precision=Precision.INT8, rate=_h100_dense(3958, Unit.TOP_PER_S)),
        ),
    )


def _nvlink4() -> LinkSpec:
    return LinkSpec(
        name="NVLink 4",
        bandwidth=_assumed(
            900 / 2, Unit.GB_PER_S, _H100 + ": NVLink 900 GB/s", formula="bidirectional / 2"
        ),
        latency=_illustrative(1, Unit.US),
    )


def _ndr400() -> LinkSpec:
    return LinkSpec(
        name="InfiniBand NDR 400",
        bandwidth=_assumed(400, Unit.GBIT_PER_S, _DGX + ": one 400 Gb/s port per GPU"),
        latency=_illustrative(2, Unit.US),
    )


def dgx_h100_node() -> NodeSpec:
    """A DGX H100: 8 H100s on NVLink 4 and 2 TiB of host memory."""
    return NodeSpec(
        name="DGX-H100",
        accelerator=h100_accelerator(),
        accelerators_per_node=8,
        intra_node_link=_nvlink4(),
        host_memory=_assumed(2, Unit.TIB, _DGX, formula=_BINARY),
    )


def _fleet_failures() -> FailureSpec:
    return FailureSpec(
        components=(
            ComponentReliability(
                component=Component.ACCELERATOR, mtbf=_illustrative(50_000, Unit.H)
            ),
            ComponentReliability(component=Component.NODE, mtbf=_illustrative(20_000, Unit.H)),
            ComponentReliability(component=Component.LINK, mtbf=_illustrative(100_000, Unit.H)),
        )
    )


def _parallel_fs() -> StorageSpec:
    return StorageSpec(
        name="parallel filesystem",
        capacity=_illustrative(10, Unit.PB),
        read_bandwidth=_illustrative(1, Unit.TB_PER_S),
        write_bandwidth=_illustrative(500, Unit.GB_PER_S),
    )


_RTX5060 = "NVIDIA GeForce RTX 5060 specifications"
_RTX5060_MEMORY = _RTX5060 + ": 8 GB GDDR7, 128-bit bus at 28 Gbps"
_RTX5060_CORES = _RTX5060 + ": 3840 CUDA cores, 2.50 GHz boost"
_DESKTOP = "RTX 5060 desktop preset: Ryzen 7 9700X, 32 GB RAM"
_WSL2_HOST = (
    "WSL2 reference host: Ubuntu 24.04.3 on the Ryzen 7 9700X / RTX 5060 desktop PC,"
    " WSL default memory share, measured 2026-12-21"
)
# NVIDIA publishes no per-precision table for the RTX 5060, so tensor rates per SM per
# cycle come from the same-generation RTX 5070's table (48 SMs at 2512 MHz, 128 CUDA cores
# per SM), FP16, BF16 and FP8 with FP32 accumulate (T24-D1, T24-D2); INT8 in TOP/s (T29-D3).
_RTX5070 = "NVIDIA RTX Blackwell GPU Architecture whitepaper, Table 6, RTX 5070 at 48 SMs, 2512 MHz"


def _rtx5060_tensor(precision: Precision, per_sm_cycle: int, rtx5070: str) -> PeakCompute:
    sms = 3840 / 128
    unit = Unit.TOP_PER_S if precision.is_integer else Unit.TFLOP_PER_S
    per = "op_per_sm_cycle" if precision.is_integer else "flop_per_sm_cycle"
    return PeakCompute(
        precision=precision,
        rate=_assumed(
            sms * per_sm_cycle * 2.50e9 / unit.factor,
            unit,
            f"{_RTX5060_CORES}; {_RTX5070}: {rtx5070} dense",
            formula=(
                f"cuda_cores / 128 * {per} * boost_clock, {per} = "
                f"round(rtx5070_dense / (48 * 2.512 GHz)) = {per_sm_cycle}"
            ),
        ),
    )


def desktop_cluster() -> ClusterSpec:
    """A desktop as a one-node cluster: an RTX 5060 and a Ryzen 7 9700X with 32 GiB of RAM.

    The GPU has a dense peak for each precision it runs natively, INT8 in TOP/s.
    """
    gpu = AcceleratorSpec(
        name="RTX-5060",
        memory=_assumed(8, Unit.GIB, _RTX5060_MEMORY, formula=_BINARY),
        memory_bandwidth=_assumed(
            128 * 28 / 8, Unit.GB_PER_S, _RTX5060_MEMORY, formula="bus_bits * gbps_per_pin / 8"
        ),
        peak_compute=(
            PeakCompute(
                precision=Precision.FP32,
                rate=_assumed(
                    3840 * 2 * 2.50e9 / 1e12,
                    Unit.TFLOP_PER_S,
                    _RTX5060_CORES,
                    formula="cuda_cores * 2 FLOP per cycle * boost_clock",
                ),
            ),
            _rtx5060_tensor(Precision.TF32, 256, "TF32 30.9 TFLOP/s"),
            _rtx5060_tensor(Precision.BF16, 512, "BF16 61.7 TFLOP/s with FP32 accumulate"),
            _rtx5060_tensor(Precision.FP16, 512, "FP16 61.7 TFLOP/s with FP32 accumulate"),
            _rtx5060_tensor(Precision.FP8, 1024, "FP8 123.5 TFLOP/s with FP32 accumulate"),
            _rtx5060_tensor(Precision.FP4, 4096, "FP4 493.9 TFLOP/s with FP32 accumulate"),
            _rtx5060_tensor(Precision.INT8, 2048, "INT8 246.9 TOPS"),
        ),
    )
    node = NodeSpec(
        name="rtx5060-desktop",
        accelerator=gpu,
        accelerators_per_node=1,
        host_memory=_assumed(32, Unit.GIB, _DESKTOP, formula=_BINARY),
    )
    return ClusterSpec(
        name="desktop",
        node=node,
        node_count=1,
        storage=StorageSpec(
            name="local disk",
            capacity=_illustrative(1, Unit.TB),
            read_bandwidth=_illustrative(3, Unit.GB_PER_S),
            write_bandwidth=_illustrative(2, Unit.GB_PER_S),
        ),
    )


def one_node_cluster() -> ClusterSpec:
    """One DGX H100: 8 GPUs on NVLink, no network above the node."""
    return ClusterSpec(
        name="one-node",
        node=dgx_h100_node(),
        node_count=1,
        storage=_parallel_fs(),
        failures=_fleet_failures(),
    )


def multi_rack_cluster() -> ClusterSpec:
    """16 DGX H100s (128 GPUs): 4 racks of 4 nodes under a spine that tapers 2:1."""
    return ClusterSpec(
        name="multi-rack",
        node=dgx_h100_node(),
        node_count=16,
        tiers=(
            NetworkTier(name="rack", group_size=4, link=_ndr400()),
            NetworkTier(name="spine", group_size=4, link=_ndr400(), oversubscription=2.0),
        ),
        storage=_parallel_fs(),
        failures=_fleet_failures(),
    )


def desktop_host_profile() -> HostProfile:
    """The reference host, Ubuntu 24.04 on WSL2 on the desktop PC, as the profiler would
    report it.

    ``os`` is ``platform.platform()`` there, and ``cpu_cores`` is ``os.cpu_count()``: 16
    logical CPUs, the 9700X's 8 cores at 2 threads each, all of which WSL gives the distro
    by default. ``memory`` is what the distro sees, Measured: WSL gives it about half the
    PC's 32 GB, and host-safety limits use that figure. The GPU numbers are Assumed from the
    parts' specs; the version strings are illustrative.
    """
    return HostProfile(
        cpu="AMD Ryzen 7 9700X 8-Core Processor",
        cpu_cores=16,
        memory=Value(
            magnitude=16175296,
            unit=Unit.KIB,
            provenance=Provenance.MEASURED,
            derivation=Derivation(formula="MemTotal in /proc/meminfo", source=_WSL2_HOST),
        ),
        os="Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.39",
        accelerator=HostAccelerator(
            name="NVIDIA GeForce RTX 5060",
            memory=_assumed(8, Unit.GIB, _RTX5060_MEMORY, formula=_BINARY),
            compute_capability=(12, 0),
            precisions=(
                Precision.FP32,
                Precision.TF32,
                Precision.BF16,
                Precision.FP16,
                Precision.FP8,
                Precision.FP4,
                Precision.INT8,
            ),
            driver_version="580.00",
            cuda_version="12.8",
        ),
        torch_version="2.9.0+cu128",
    )


def large_dense_preset() -> Preset:
    """The large dense model on the multi-rack cluster for 15T tokens, under an example plan.

    TP 8 within a node, PP 4 and DP 4 fill the 128 GPUs; the batch is 2048 sequences of
    8192 tokens, the model's full context (about 16M tokens a step).
    """
    return Preset(
        name="large-dense-multi-rack",
        model=large_dense_model(),
        model_source="meta-llama/Meta-Llama-3-70B config.json",
        training_tokens=_assumed(
            15e12,
            Unit.TOKENS,
            "Meta Llama 3 model card: pretrained on over 15T tokens",
            formula="model card value, a lower bound",
        ),
        cluster=multi_rack_cluster(),
        cluster_source=_ILLUSTRATIVE,
        plan=ParallelPlan(
            tensor_model_parallel_size=8,
            pipeline_model_parallel_size=4,
            data_parallel_size=4,
            sequence_parallel=True,
            micro_batch_size=1,
            global_batch_size=2048,
            seq_length=8192,
        ),
        plan_source=_ILLUSTRATIVE,
    )


def _curve(
    op: OpKind, precision: Precision, unit: Unit, points: tuple[tuple[float, float], ...]
) -> EfficiencyCurve:
    return EfficiencyCurve(
        op=op,
        precision=precision,
        size_unit=unit,
        points=tuple(EfficiencyPoint(size=s, efficiency=e) for s, e in points),
    )


_COMPUTE_BOUND = ((1e9, 0.15), (1e11, 0.5), (1e13, 0.75))
_MEMORY_BOUND = ((1e6, 0.2), (1e8, 0.7), (1e10, 0.85))


def h100_calibration() -> Calibration:
    """Assumed efficiency curves for the H100, as a catalogue would hold them (T27-D3).

    Illustrative: efficiency rises with op size, compute-bound ops sized in FLOP against
    peak compute, memory-bound ones in bytes against memory bandwidth. BF16 for every op
    kind, and FP8 for GEMMs.
    """
    memory_bound = (OpKind.ELEMENTWISE, OpKind.NORM, OpKind.REDUCTION, OpKind.MEMCPY)
    return Calibration(
        accelerator=h100_accelerator().name,
        provenance=Provenance.ASSUMED,
        source=_ILLUSTRATIVE,
        curves=(
            _curve(OpKind.GEMM, Precision.BF16, Unit.FLOP, _COMPUTE_BOUND),
            _curve(OpKind.GEMM, Precision.FP8, Unit.FLOP, _COMPUTE_BOUND),
            _curve(OpKind.ATTENTION, Precision.BF16, Unit.FLOP, _COMPUTE_BOUND),
            *(_curve(op, Precision.BF16, Unit.B, _MEMORY_BOUND) for op in memory_bound),
        ),
    )


def large_dense_placement() -> Placement:
    """Every accelerator of the multi-rack cluster: the large dense preset's placement."""
    cluster = multi_rack_cluster()
    return cluster.placement(
        nodes=tuple(range(cluster.node_count)),
        accelerators_per_node=cluster.node.accelerators_per_node,
    )


def large_dense_step_cost() -> StepCost:
    """One step of the large dense preset, as the fake performance model costs it."""
    preset = large_dense_preset()
    return FakePerformanceModel().training_step(
        preset.model, preset.plan, preset.cluster, large_dense_placement(), h100_calibration()
    )


def large_dense_run_estimate() -> RunEstimate:
    """The large dense preset's whole run (15T tokens), as the fake performance model costs it."""
    preset = large_dense_preset()
    return FakePerformanceModel().training_run(
        preset.model,
        preset.plan,
        preset.cluster,
        large_dense_placement(),
        h100_calibration(),
        preset.training_tokens,
    )


def large_dense_memory_report() -> MemoryReport:
    """The large dense preset's memory per pipeline stage, as the fake costs it; it fits."""
    preset = large_dense_preset()
    return FakePerformanceModel().memory(preset.model, preset.plan, preset.cluster)


def large_dense_checkpoint_cost() -> CheckpointCost:
    """Checkpointing the large dense preset to its cluster's storage, as the fake costs it."""
    preset = large_dense_preset()
    return FakePerformanceModel().checkpoint(preset.model, preset.plan, preset.cluster)


def large_dense_serving_layout() -> ServingLayout:
    """A replica of the large dense model on one 8-accelerator node: TP 8, an FP8 KV cache."""
    return ServingLayout(tensor_parallel_size=8, kv_cache_precision=Precision.FP8)


def decode_batch_state() -> BatchState:
    """A decode iteration: 64 sequences, each one new token on 2,048 cached ones."""
    return BatchState(
        sequences=tuple(SequenceState(new_tokens=1, cached_tokens=2048) for _ in range(64))
    )


def large_dense_serving_iteration_cost() -> ServingIterationCost:
    """The decode batch on the large dense serving layout, as the fake costs it."""
    preset = large_dense_preset()
    return FakePerformanceModel().serving_iteration(
        preset.model,
        decode_batch_state(),
        large_dense_serving_layout(),
        preset.cluster,
        h100_calibration(),
    )


def large_dense_serving_memory() -> ServingMemory:
    """The large dense serving layout's weights and KV cache, as the fake sizes them."""
    preset = large_dense_preset()
    return FakePerformanceModel().serving_memory(
        preset.model, large_dense_serving_layout(), preset.cluster
    )


def gpu_utilization_sample() -> MetricSample:
    """GPU 3 of node 12 of the multi-rack cluster, 87% busy an hour in: Modeled, illustrative."""
    return MetricSample(
        name=GPU_UTILIZATION.name,
        labels=FrozenMap({"cluster": multi_rack_cluster().name, "node": "12", "gpu": "3"}),
        value=Value(
            magnitude=87.0,
            unit=Unit.PERCENT,
            provenance=Provenance.MODELED,
            derivation=Derivation(formula="illustrative", source=_ILLUSTRATIVE),
        ),
        t=VirtualTime(3600.0),
    )


def time_to_first_token_sample() -> MetricSample:
    """A simulated request's time to first token on a deployment: Modeled, illustrative."""
    return MetricSample(
        name=TIME_TO_FIRST_TOKEN.name,
        labels=FrozenMap({"deployment": "chat-deploy", "model_name": "chat-model:v4"}),
        value=Value(
            magnitude=0.42,
            unit=Unit.S,
            provenance=Provenance.MODELED,
            band=(0.35, 0.5),
            derivation=Derivation(formula="queueing + prefill", source=_ILLUSTRATIVE),
        ),
        t=VirtualTime(7200.5),
    )


def measured_time_to_first_token_sample() -> MetricSample:
    """A request the real proxy engine answered: Measured at proxy scale, illustrative."""
    return MetricSample(
        name=TIME_TO_FIRST_TOKEN.name,
        labels=FrozenMap({"deployment": "chat-deploy", "model_name": "chat-model:v4"}),
        value=Value(magnitude=0.031, unit=Unit.S, provenance=Provenance.MEASURED),
        t=VirtualTime(7200.5),
    )


def tiny_dense_run_record() -> RunRecord:
    """The record of a tiny dense proxy run on the desktop host: illustrative versions."""
    return RunRecord(
        run_id=RunId("run-1"),
        seed=1234,
        versions=SoftwareVersions(
            orrery="0.0.0",
            python="3.13.0",
            platform="illustrative",
            packages=FrozenMap({"orrery-lab": "0.0.0", "pydantic": "2.14.4"}),
        ),
        config=freeze_json({"model": "tiny-dense", "tokens": 240_000_000}),
        host_profile=desktop_host_profile(),
    )


def fineweb_edu_source() -> DatasetSource:
    """FineWeb-Edu's 10B-token sample on the Hugging Face Hub: the default proxy data."""
    return DatasetSource(
        dataset=HfDatasetId("HuggingFaceFW/fineweb-edu"), subset="sample-10BT", split="train"
    )


def fineweb_edu_data_record() -> DataRecord:
    """FineWeb-Edu's sample, used as published, under its ODC-By 1.0 licence (FR-DP-1).

    The tokenizer is an illustrative public Llama tokenizer of the tiny model's vocabulary.
    """
    return DataRecord(
        source=fineweb_edu_source(),
        licence="ODC-By-1.0",
        tokenizer=HfModelId("hf-internal-testing/llama-tokenizer"),
    )


def tiny_dense_training_job() -> TrainingJob:
    """Ten steps of the tiny dense model on FineWeb-Edu, on one device: illustrative settings."""
    return TrainingJob(
        run_id=RunId("run-1"),
        model=tiny_dense_model(),
        plan=ParallelPlan(micro_batch_size=8, global_batch_size=32, seq_length=512),
        dataset=fineweb_edu_source(),
        tokenizer=HfModelId("hf-internal-testing/llama-tokenizer"),
        steps=10,
        seed=1234,
        hyperparameters=Hyperparameters(learning_rate=3e-4, warmup_steps=2, weight_decay=0.1),
    )


def wikitext_source() -> DatasetSource:
    """WikiText-103's test split on the Hugging Face Hub: held-out text for an eval."""
    return DatasetSource(
        dataset=HfDatasetId("Salesforce/wikitext"), subset="wikitext-103-raw-v1", split="test"
    )


def tiny_dense_eval_job() -> EvalJob:
    """An eval, run 3, of the tiny dense training job's last checkpoint: illustrative tasks."""
    trained = tiny_dense_training_job()
    return EvalJob(
        run_id=RunId("run-3"),
        model=trained.model,
        tokenizer=trained.tokenizer,
        checkpoint=CheckpointRef(run_id=trained.run_id, step=trained.steps),
        plan=trained.plan,
        suite="proxy-basics",
        tasks=("heldout/loss", "synthetic/copy-loss"),
        datasets=(wikitext_source(), trained.dataset),
        steps=4,
        seed=1234,
    )


def tiny_dense_eval_result() -> EvalResult:
    """A result of the tiny dense eval: illustrative Measured losses, not the fake's output."""
    job = tiny_dense_eval_job()
    return EvalResult(
        run_id=job.run_id,
        checkpoint=job.checkpoint,
        suite=job.suite,
        scores=FrozenMap(
            {
                "heldout/loss": Value(magnitude=3.4, unit=Unit.ONE, provenance=Provenance.MEASURED),
                "synthetic/copy-loss": Value(
                    magnitude=1.9, unit=Unit.ONE, provenance=Provenance.MEASURED
                ),
            }
        ),
        data=(
            DataRecord(
                source=wikitext_source(),
                licence="CC-BY-SA-3.0",
                tokenizer=job.tokenizer,
            ),
            fineweb_edu_data_record(),
        ),
    )


def tiny_dense_serving_job() -> ServingJob:
    """Run 4 serving the tiny dense training job's last checkpoint on one device: illustrative."""
    trained = tiny_dense_training_job()
    return ServingJob(
        run_id=RunId("run-4"),
        model=trained.model,
        tokenizer=trained.tokenizer,
        checkpoint=CheckpointRef(run_id=trained.run_id, step=trained.steps),
        layout=ServingLayout(),
        max_model_len=1024,
        max_num_seqs=8,
        seed=1234,
    )


def serving_request() -> ServingRequest:
    """A greedy request for 16 tokens with a prompt of about 80 words, long enough that an
    engine caching prefixes in blocks of 16 tokens reads part of it from cache when repeated,
    and far shorter than the serving job's ``max_model_len`` less ``max_tokens`` (about 100
    Llama tokens of 1008).
    """
    return ServingRequest(
        prompt=(
            "You are a careful assistant for a small research lab. The lab trains compact "
            "language models on a single desktop GPU and keeps a record of every run: the "
            "data it read, the seed it used, the checkpoints it saved and the losses it "
            "measured. A researcher asks you to explain, in two short sentences, why saving "
            "checkpoints often matters when a long training job can be interrupted by a "
            "hardware failure at any time. Answer plainly and do not use lists."
        ),
        max_tokens=16,
        temperature=0.0,
    )


# Requests and their resolutions (T12-D8), from ARCHITECTURE §8's examples. The fake
# resolver returns these; box 4's resolver must keep the same rules on the same requests.
# Box 2's numbers are the fake performance model's; the resolver's own defaults (a 1-hour
# host time budget, the proxy's model, plan, data, tokenizer, seed and hyperparameters)
# are illustrative.

RESOLVER_RUN_ID = RunId("run-1")
"""The run ID the request fixtures are resolved with."""
_DEFAULT_BUDGET = 1.0
"""The fake resolver's default host time budget, in hours: illustrative."""
_PROXY_SEED = 1234
_TOKENIZER = HfModelId("hf-internal-testing/llama-tokenizer")


def _hours(hours: float) -> Value:
    return Value(magnitude=hours, unit=Unit.H, provenance=Provenance.ASSUMED)


def _ratio(magnitude: float, formula: str) -> Value:
    return Value(
        magnitude=magnitude,
        unit=Unit.ONE,
        provenance=Provenance.MODELED,
        derivation=Derivation(formula=formula, source="fake resolver fixtures"),
    )


def _count(magnitude: float, unit: Unit, formula: str) -> Value:
    return Value(
        magnitude=float(magnitude),
        unit=unit,
        provenance=Provenance.MODELED,
        derivation=Derivation(formula=formula, source="fake resolver fixtures"),
    )


def _all_of(cluster: ClusterSpec) -> Placement:
    return cluster.placement(
        nodes=tuple(range(cluster.node_count)),
        accelerators_per_node=cluster.node.accelerators_per_node,
    )


def _estimate(model: ModelSpec, plan: ParallelPlan, cluster: ClusterSpec, tokens: int) -> Estimate:
    fake = FakePerformanceModel()
    placement = _all_of(cluster)
    count = Value(magnitude=float(tokens), unit=Unit.TOKENS, provenance=Provenance.MODELED)
    return Estimate(
        parameters=fake_parameter_count(model),
        run=fake.training_run(model, plan, cluster, placement, h100_calibration(), count),
        memory=fake.memory(model, plan, cluster),
    )


def _proxy_plan() -> ParallelPlan:
    return ParallelPlan(micro_batch_size=8, global_batch_size=32, seq_length=512)


def _resources(plan: ParallelPlan, cluster: ClusterSpec) -> Resources:
    per_node = min(plan.world_size, cluster.node.accelerators_per_node)
    return Resources(nodes=plan.world_size // per_node, accelerators_per_node=per_node)


def _target_tokens(model: ModelSpec, ratio: float, per_step: int = 1) -> Value:
    """``ratio`` tokens per parameter of ``model``, rounded up to whole steps of ``per_step``."""
    parameters = fake_parameter_count(model).magnitude
    steps = math.ceil(round(ratio * parameters) / per_step)
    return Value(
        magnitude=float(steps * per_step),
        unit=Unit.TOKENS,
        provenance=Provenance.MODELED,
        derivation=Derivation(formula=f"{ratio:g} tokens per parameter * parameters"),
    )


def _resource_origins(request: TrainingJobRequest) -> dict[str, Origin]:
    t = request.target
    return {
        "resources.nodes": Origin.DERIVED if t.nodes is None else Origin.USER,
        "resources.accelerators_per_node": Origin.DERIVED,
        "resources.time_limit": Origin.DEFAULT,
    }


def _resolved(
    request: TrainingJobRequest,
    target: TrainingTarget,
    target_origins: dict[str, Origin],
    *,
    ratio_origin: Origin,
    budget: float | None = None,
    proxy_model_origin: Origin = Origin.DERIVED,
    extra_rules: tuple[RuleApplication, ...] = (),
) -> ResolvedTrainingJob:
    """A real training resolution: the tiny dense proxy on the desktop, keeping the target's
    tokens per parameter (``ratio_origin`` says whether it is derived from the target or
    the default) unless the request sets its tokens or ``budget`` (hours; the default if
    None) caps it."""
    host = desktop_cluster()
    model = tiny_dense_model() if request.proxy.model is None else request.proxy.model
    plan = _proxy_plan()
    tokens = round(
        convert(target.training_tokens.magnitude, target.training_tokens.unit, Unit.TOKENS)
    )
    target_estimate = _estimate(target.model, target.plan, target.cluster, tokens)
    target_ratio = tokens / target_estimate.parameters.magnitude
    parameters = fake_parameter_count(model).magnitude
    # Rounded first, so a proxy of the target's own model trains exactly the target's tokens.
    proxy_target = round(target_ratio * parameters)
    if request.proxy.training_tokens is not None:
        proxy_target = round(request.proxy.training_tokens.magnitude)
    steps = math.ceil(proxy_target / plan.tokens_per_step)
    hours = _DEFAULT_BUDGET if budget is None else budget
    step_s = (
        FakePerformanceModel()
        .training_step(model, plan, host, _all_of(host), h100_calibration())
        .total.magnitude
    )
    budget_steps = math.floor(hours * 3600 / step_s)
    while budget_steps * step_s > hours * 3600:
        budget_steps -= 1
    capped = budget_steps < steps
    steps = min(steps, budget_steps)
    proxy = TrainingJob(
        run_id=RESOLVER_RUN_ID,
        model=model,
        plan=plan,
        dataset=fineweb_edu_source(),
        tokenizer=_TOKENIZER,
        steps=steps,
        seed=_PROXY_SEED,
        hyperparameters=Hyperparameters(learning_rate=3e-4, warmup_steps=100, weight_decay=0.1),
    )
    proxy_estimate = _estimate(model, plan, host, steps * plan.tokens_per_step)
    rules = [
        *extra_rules,
        RuleApplication(
            rule=ProxyRule.SCALE_BATCH,
            target=_count(target.plan.tokens_per_step, Unit.TOKENS, "target tokens per step"),
            proxy=_count(plan.tokens_per_step, Unit.TOKENS, "proxy tokens per step"),
            fields=("proxy.plan",),
            note="the host's batch of 32 sequences of 512 tokens",
        ),
    ]
    if proxy_model_origin is Origin.DERIVED:
        rules.append(
            RuleApplication(
                rule=ProxyRule.FIT_HOST,
                target=target_estimate.parameters,
                proxy=proxy_estimate.parameters,
                fields=("proxy.model",),
                note="the largest model that fits the host: the tiny dense model",
            )
        )
    conflicts: tuple[Conflict, ...] = ()
    steps_origin = Origin.DERIVED if ratio_origin is Origin.DERIVED else Origin.DEFAULT
    if request.proxy.training_tokens is not None:
        steps_origin = Origin.USER
    if capped:
        steps_origin = Origin.DERIVED
        used = proxy_tokens(proxy) / parameters
        rules.append(
            RuleApplication(
                rule=ProxyRule.TIME_BUDGET,
                proxy=proxy_estimate.run.time,
                fields=("proxy.steps",),
                note=f"the steps that fit in {hours:g} h of host time",
            )
        )
        conflicts = (
            Conflict(
                rule=ProxyRule.TOKENS_PER_PARAMETER,
                default=_ratio(target_ratio, "target tokens / target parameters"),
                used=_ratio(used, "proxy tokens / proxy parameters"),
                reason=f"keeping it would take longer than the {hours:g} h time budget",
            ),
        )
    elif steps_origin is Origin.DERIVED:
        rules.append(
            RuleApplication(
                rule=ProxyRule.TOKENS_PER_PARAMETER,
                target=_ratio(target_ratio, "target tokens / target parameters"),
                proxy=_ratio(proxy_tokens(proxy) / parameters, "proxy tokens / proxy parameters"),
                fields=("proxy.steps",),
                note=f"the target's {target_ratio:.4g} tokens per parameter",
            )
        )
    origins = {
        **target_origins,
        **_resource_origins(request),
        "fidelity": Origin.DEFAULT,
        "proxy.model": proxy_model_origin,
        "proxy.plan": Origin.DERIVED,
        "proxy.dataset": Origin.DEFAULT,
        "proxy.tokenizer": Origin.DEFAULT,
        "proxy.steps": steps_origin,
        "proxy.seed": Origin.DEFAULT,
        "proxy.hyperparameters": Origin.DEFAULT,
        "time_budget": Origin.DEFAULT if budget is None else Origin.USER,
    }
    return ResolvedTrainingJob(
        request=request,
        target=target,
        proxy=proxy,
        fidelity=Fidelity.REAL,
        resources=_resources(target.plan, target.cluster),
        time_budget=_hours(hours) if budget is None else request.proxy.time_budget,
        origins=FrozenMap(origins),
        proxy_plan=tuple(rules),
        conflicts=conflicts,
        target_estimate=target_estimate,
        proxy_estimate=proxy_estimate,
    )


def _preset_target() -> TrainingTarget:
    preset = large_dense_preset()
    return TrainingTarget(
        model=preset.model,
        cluster=preset.cluster,
        plan=preset.plan,
        training_tokens=preset.training_tokens,
    )


def _marked(origin: Origin, *fields: str) -> dict[str, Origin]:
    return {f"target.{field}": origin for field in fields}


_TARGET = ("model", "cluster", "plan", "training_tokens")


def preset_training_request() -> TrainingJobRequest:
    """ "Train ``<preset>``": the large dense preset, nothing else set (ARCHITECTURE §8)."""
    return TrainingJobRequest(target=TrainingTargetRequest(preset=large_dense_preset().name))


def preset_training_resolution() -> ResolvedTrainingJob:
    """The preset's target; the largest proxy that fits the host, at the target's tokens per
    parameter, which the default 1-hour host time budget caps: a relaxed rule."""
    return _resolved(
        preset_training_request(),
        _preset_target(),
        _marked(Origin.PRESET, *_TARGET),
        ratio_origin=Origin.DERIVED,
    )


def _same_as_target() -> RuleApplication:
    return RuleApplication(
        rule=ProxyRule.SAME_AS_TARGET,
        fields=tuple(f"target.{field}" for field in _TARGET),
        note="no target given, so the target is the proxy on the host",
    )


def host_budget_training_request() -> TrainingJobRequest:
    """ "Train a model of size X on my machine for 8 hours": no target (ARCHITECTURE §8)."""
    return TrainingJobRequest(
        proxy=TrainingProxyRequest(model=tiny_dense_model(), time_budget=_hours(8))
    )


def host_budget_training_resolution() -> ResolvedTrainingJob:
    """No target, so the target is the proxy: the tiny model on the desktop, at the default
    20 tokens per parameter, well within the 8 hours, which are a limit (T12-D11)."""
    request = host_budget_training_request()
    model = tiny_dense_model()
    target = TrainingTarget(
        model=model,
        cluster=desktop_cluster(),
        plan=_proxy_plan(),
        training_tokens=_target_tokens(
            model, DEFAULT_TOKENS_PER_PARAMETER, _proxy_plan().tokens_per_step
        ),
    )
    return _resolved(
        request,
        target,
        _marked(Origin.DERIVED, *_TARGET),
        ratio_origin=Origin.DEFAULT,
        budget=8,
        proxy_model_origin=Origin.USER,
        extra_rules=(_same_as_target(),),
    )


def _proxied_target() -> TrainingTarget:
    model = large_dense_model()
    return TrainingTarget(
        model=model,
        cluster=multi_rack_cluster(),
        plan=large_dense_preset().plan,
        training_tokens=_target_tokens(model, DEFAULT_TOKENS_PER_PARAMETER),
    )


def _proxied_origins() -> dict[str, Origin]:
    return {
        "target.model": Origin.USER,
        "target.cluster": Origin.USER,
        "target.plan": Origin.DERIVED,
        "target.training_tokens": Origin.DEFAULT,
    }


def proxied_training_request() -> TrainingJobRequest:
    """ "70B on the multi-rack cluster's 16 nodes, proxied by the tiny model in 12 hours"
    (ARCHITECTURE §8, on the 128-GPU fixture cluster)."""
    return TrainingJobRequest(
        target=TrainingTargetRequest(
            model=large_dense_model(), cluster=multi_rack_cluster(), nodes=16
        ),
        proxy=TrainingProxyRequest(model=tiny_dense_model(), time_budget=_hours(12)),
    )


def proxied_training_resolution() -> ResolvedTrainingJob:
    """Target tokens at the default 20 per parameter; the layout box 2 found (the preset's);
    the proxy at the same ratio, under an hour, so the 12-hour limit is slack."""
    return _resolved(
        proxied_training_request(),
        _proxied_target(),
        _proxied_origins(),
        ratio_origin=Origin.DERIVED,
        budget=12,
        proxy_model_origin=Origin.USER,
    )


_SHORT_STEPS = 128
"""How many steps the short training fixtures' proxies run: past the default 100-step warmup,
and few enough that a lab check can train several to their end."""


def _short_proxy_tokens() -> Value:
    return Value(
        magnitude=float(_SHORT_STEPS * _proxy_plan().tokens_per_step),
        unit=Unit.TOKENS,
        provenance=Provenance.ASSUMED,
    )


def short_training_request() -> TrainingJobRequest:
    """``proxied_training_request`` with the proxy's tokens set, to 128 steps: the target is
    as large, but a lab check runs the proxy in a moment."""
    return TrainingJobRequest(
        target=TrainingTargetRequest(
            model=large_dense_model(), cluster=multi_rack_cluster(), nodes=16
        ),
        proxy=TrainingProxyRequest(model=tiny_dense_model(), training_tokens=_short_proxy_tokens()),
    )


def short_training_resolution() -> ResolvedTrainingJob:
    """The proxied fixture's target; the proxy trains the 128 steps the request sets."""
    return _resolved(
        short_training_request(),
        _proxied_target(),
        _proxied_origins(),
        ratio_origin=Origin.DERIVED,
        proxy_model_origin=Origin.USER,
    )


def short_host_training_request() -> TrainingJobRequest:
    """``host_budget_training_request`` with the tokens set, to 128 steps, instead of a budget:
    no target, so a one-node job."""
    return TrainingJobRequest(
        proxy=TrainingProxyRequest(model=tiny_dense_model(), training_tokens=_short_proxy_tokens())
    )


def short_host_training_resolution() -> ResolvedTrainingJob:
    """No target, so the target is the proxy: the tiny model on the desktop, for 128 steps."""
    return _resolved(
        short_host_training_request(),
        TrainingTarget(
            model=tiny_dense_model(),
            cluster=desktop_cluster(),
            plan=_proxy_plan(),
            training_tokens=_short_proxy_tokens(),
        ),
        _marked(Origin.DERIVED, *_TARGET),
        ratio_origin=Origin.DEFAULT,
        proxy_model_origin=Origin.USER,
        extra_rules=(_same_as_target(),),
    )


def conflicting_budget_training_request() -> TrainingJobRequest:
    """A fixed proxy size and a 10-minute budget, too short for the target's ratio (PRD §4.7)."""
    return TrainingJobRequest(
        target=TrainingTargetRequest(
            model=large_dense_model(), cluster=multi_rack_cluster(), nodes=16
        ),
        proxy=TrainingProxyRequest(model=tiny_dense_model(), time_budget=_hours(1 / 6)),
    )


def conflicting_budget_training_resolution() -> ResolvedTrainingJob:
    """The proxy trains what fits in 10 minutes: a lower tokens-per-parameter ratio, a conflict."""
    return _resolved(
        conflicting_budget_training_request(),
        _proxied_target(),
        _proxied_origins(),
        ratio_origin=Origin.DERIVED,
        budget=1 / 6,
        proxy_model_origin=Origin.USER,
    )


def default_proxy_training_request() -> TrainingJobRequest:
    """The large dense model on the multi-rack cluster, nothing set on the proxy."""
    return TrainingJobRequest(
        target=TrainingTargetRequest(
            model=large_dense_model(), cluster=multi_rack_cluster(), nodes=16
        )
    )


def default_proxy_training_resolution() -> ResolvedTrainingJob:
    """The default proxy, at the target's default 20 tokens per parameter, in under an hour."""
    return _resolved(
        default_proxy_training_request(),
        _proxied_target(),
        _proxied_origins(),
        ratio_origin=Origin.DERIVED,
    )


def oversized_proxy_training_request() -> TrainingJobRequest:
    """The large dense model asked for as the proxy too: it cannot fit the host's 8 GiB."""
    return TrainingJobRequest(
        target=TrainingTargetRequest(
            model=large_dense_model(), cluster=multi_rack_cluster(), nodes=16
        ),
        proxy=TrainingProxyRequest(model=large_dense_model()),
    )


def oversized_proxy_infeasible() -> Infeasible:
    """Infeasible: the proxy does not fit; the nearest request leaves the proxy to the rules."""
    return Infeasible(
        request=oversized_proxy_training_request(),
        reason="the proxy model needs more memory than the host's accelerator holds",
        nearest=default_proxy_training_request(),
    )


def modeled_training_request() -> TrainingJobRequest:
    """The preset as a Modeled job, a simulated researcher's: no proxy (PRD §4.3)."""
    return TrainingJobRequest(
        target=TrainingTargetRequest(preset=large_dense_preset().name),
        fidelity=Fidelity.MODELED,
    )


def modeled_training_resolution() -> ResolvedTrainingJob:
    """The preset's target only: nothing runs for real."""
    target = _preset_target()
    origins = {
        **_marked(Origin.PRESET, *_TARGET),
        **_resource_origins(modeled_training_request()),
        "fidelity": Origin.USER,
    }
    return ResolvedTrainingJob(
        request=modeled_training_request(),
        target=target,
        proxy=None,
        fidelity=Fidelity.MODELED,
        resources=_resources(target.plan, target.cluster),
        time_budget=None,
        origins=FrozenMap(origins),
        target_estimate=_estimate(
            target.model,
            target.plan,
            target.cluster,
            round(
                convert(target.training_tokens.magnitude, target.training_tokens.unit, Unit.TOKENS)
            ),
        ),
        proxy_estimate=None,
    )


_TRAINED = CheckpointRef(run_id=RunId("run-2"), step=10)
"""The checkpoint the eval and serving requests use: run 2's, of the tiny dense model."""


def _from_checkpoint(*fields: str) -> RuleApplication:
    return RuleApplication(
        rule=ProxyRule.FROM_CHECKPOINT,
        fields=tuple(f"proxy.{field}" for field in fields),
        note="as run 2 was trained: the tiny dense model and its tokenizer",
    )


def eval_request() -> EvalJobRequest:
    """Evaluate run 2's checkpoint on two tasks of a suite; the rest is left to the resolver."""
    return EvalJobRequest(
        checkpoint=_TRAINED, suite="proxy-basics", tasks=("heldout/loss", "synthetic/copy-loss")
    )


def eval_resolution() -> ResolvedEvalJob:
    """The eval with the checkpoint's model and tokenizer, the host's batch, two datasets,
    4 batches and the default seed: illustrative defaults."""
    request = eval_request()
    return ResolvedEvalJob(
        request=request,
        proxy=EvalJob(
            run_id=RESOLVER_RUN_ID,
            model=tiny_dense_model(),
            tokenizer=_TOKENIZER,
            checkpoint=_TRAINED,
            plan=_proxy_plan(),
            suite="proxy-basics",
            tasks=("heldout/loss", "synthetic/copy-loss"),
            datasets=(wikitext_source(), fineweb_edu_source()),
            steps=4,
            seed=_PROXY_SEED,
        ),
        origins=FrozenMap(
            {
                "proxy.model": Origin.DERIVED,
                "proxy.tokenizer": Origin.DERIVED,
                "proxy.checkpoint": Origin.USER,
                "proxy.plan": Origin.DERIVED,
                "proxy.suite": Origin.USER,
                "proxy.tasks": Origin.USER,
                "proxy.datasets": Origin.DEFAULT,
                "proxy.steps": Origin.DEFAULT,
                "proxy.seed": Origin.DEFAULT,
            }
        ),
        proxy_plan=(
            _from_checkpoint("model", "tokenizer"),
            RuleApplication(
                rule=ProxyRule.SCALE_BATCH,
                fields=("proxy.plan",),
                note="the host's batch of 32 sequences of 512 tokens",
            ),
        ),
    )


def serving_job_request() -> ServingJobRequest:
    """Serve run 2's checkpoint, batching at most 8 sequences."""
    return ServingJobRequest(checkpoint=_TRAINED, max_num_seqs=8)


def serving_resolution() -> ResolvedServingJob:
    """The checkpoint's model and tokenizer up to its 1024-token context, on the default
    one-device layout, with the default seed."""
    return ResolvedServingJob(
        request=serving_job_request(),
        proxy=ServingJob(
            run_id=RESOLVER_RUN_ID,
            model=tiny_dense_model(),
            tokenizer=_TOKENIZER,
            checkpoint=_TRAINED,
            layout=ServingLayout(),
            max_model_len=1024,
            max_num_seqs=8,
            seed=_PROXY_SEED,
        ),
        origins=FrozenMap(
            {
                "proxy.model": Origin.DERIVED,
                "proxy.tokenizer": Origin.DERIVED,
                "proxy.checkpoint": Origin.USER,
                "proxy.layout": Origin.DEFAULT,
                "proxy.max_model_len": Origin.DERIVED,
                "proxy.max_num_seqs": Origin.USER,
                "proxy.seed": Origin.DEFAULT,
            }
        ),
        proxy_plan=(_from_checkpoint("model", "tokenizer", "max_model_len"),),
    )


def resolutions() -> tuple[tuple[JobRequest, ResolvedJob | Infeasible], ...]:
    """Every request fixture with its resolution under ``RESOLVER_RUN_ID``, in a fixed order.

    The fake resolver returns these; ``check_resolver`` holds a resolver to their rules.
    """
    return (
        (preset_training_request(), preset_training_resolution()),
        (host_budget_training_request(), host_budget_training_resolution()),
        (proxied_training_request(), proxied_training_resolution()),
        (short_training_request(), short_training_resolution()),
        (short_host_training_request(), short_host_training_resolution()),
        (conflicting_budget_training_request(), conflicting_budget_training_resolution()),
        (default_proxy_training_request(), default_proxy_training_resolution()),
        (oversized_proxy_training_request(), oversized_proxy_infeasible()),
        (modeled_training_request(), modeled_training_resolution()),
        (eval_request(), eval_resolution()),
        (serving_job_request(), serving_resolution()),
    )


# The model registry (FR-MR-1): the tiny dense training run, run 1, registered as
# ``chat-model:v1`` and gated on its eval, run 3. Actors, times and thresholds are illustrative.

CHAT_MODEL = ModelName("chat-model")


def tiny_dense_lineage() -> Lineage:
    """Run 1's lineage: the tiny dense model, FineWeb-Edu, its run record, and no parent."""
    return Lineage(
        model=tiny_dense_model(),
        data=(fineweb_edu_data_record(),),
        record=tiny_dense_run_record(),
    )


def tiny_dense_model_version() -> ModelVersion:
    """``chat-model:v1``: run 1's last checkpoint, registered as a candidate at one hour."""
    trained = tiny_dense_training_job()
    return ModelVersion(
        name=CHAT_MODEL,
        version=1,
        checkpoint=CheckpointRef(run_id=trained.run_id, step=trained.steps),
        lineage=tiny_dense_lineage(),
        registered_by="release-manager",
        registered_at=VirtualTime(3600),
    )


def passing_gate_result() -> GateResult:
    """A held-out loss of at most 3.5: the eval's 3.4 passes."""
    return GateResult(
        result=tiny_dense_eval_result(), task="heldout/loss", bound=Bound.AT_MOST, threshold=3.5
    )


def failing_gate_result() -> GateResult:
    """A held-out loss of at most 3.0: the eval's 3.4 fails."""
    return GateResult(
        result=tiny_dense_eval_result(), task="heldout/loss", bound=Bound.AT_MOST, threshold=3.0
    )


def staged_model_version() -> ModelVersion:
    """``chat-model:v1`` promoted to staging at two hours, on its passing gate."""
    return ModelVersion.model_validate(
        {
            **dict(tiny_dense_model_version()),
            "history": (
                StageChange(
                    from_stage=Stage.CANDIDATE,
                    to_stage=Stage.STAGING,
                    actor="release-manager",
                    t=VirtualTime(7200),
                    reason="held-out loss within the staging gate",
                    gates=(passing_gate_result(),),
                ),
            ),
        }
    )


# What happened in the lab (GAP-1): one training job on the one-node cluster, run 1, that
# checkpoints, loses its node, restarts from the checkpoint and completes. Times,
# lost work and accelerator time are illustrative.

_JOB = JobId(1)
_ONE_NODE = Placement(cluster="one-node", nodes=(0,), accelerators_per_node=8)


def _gpu_hours(hours: float) -> Value:
    return Value(
        magnitude=hours,
        unit=Unit.GPU_H,
        provenance=Provenance.MODELED,
        derivation=Derivation(formula="accelerators x virtual hours", source="fixture"),
    )


def training_job_events() -> EventLog:
    """Run 1 submitted and started at 0, checkpointed at 1 h, its node's accelerator fails at
    1.5 h (4 GPU-h lost), the node is drained and resumed, the job restarts from the
    checkpoint at 2 h and completes at 3 h with its checkpoint and data record."""
    run = RunId("run-1")
    checkpoint = CheckpointRef(run_id=run, step=5)
    last = CheckpointRef(run_id=run, step=10)
    return EventLog(
        events=(
            JobSubmitted(seq=0, t=VirtualTime(0), job_id=_JOB, run_id=run),
            JobStarted(seq=1, t=VirtualTime(0), placement=_ONE_NODE, job_id=_JOB, run_id=run),
            JobCheckpointed(
                seq=2, t=VirtualTime(3600), checkpoint=checkpoint, job_id=_JOB, run_id=run
            ),
            NodeFailed(
                seq=3,
                t=VirtualTime(5400),
                node=0,
                cause=FailureCause.MTBF,
                component=Component.ACCELERATOR,
            ),
            JobFailed(
                seq=4,
                t=VirtualTime(5400),
                cause=FailureCause.MTBF,
                component=Component.ACCELERATOR,
                node=0,
                lost_work=_gpu_hours(4.0),
                job_id=_JOB,
                run_id=run,
            ),
            NodeDrained(seq=5, t=VirtualTime(5400), node=0, reason="accelerator failure"),
            NodeResumed(seq=6, t=VirtualTime(7200), node=0),
            JobRestarted(
                seq=7,
                t=VirtualTime(7200),
                placement=_ONE_NODE,
                checkpoint=checkpoint,
                job_id=_JOB,
                run_id=run,
            ),
            JobEnded(
                seq=8,
                t=VirtualTime(10800),
                state=JobState.COMPLETED,
                checkpoint=last,
                data=(fineweb_edu_data_record(),),
                job_id=_JOB,
                run_id=run,
            ),
        )
    )


def training_job_accounting() -> JobAccounting:
    """The training job's accounting: 3 h elapsed on 8 GPUs, less the 30 minutes down: 20
    GPU-h, the lost 4 included; one failure, one restart."""
    return JobAccounting(
        job_id=_JOB,
        run_id=RunId("run-1"),
        state=JobState.COMPLETED,
        submit=VirtualTime(0),
        start=VirtualTime(0),
        end=VirtualTime(10800),
        accelerators=8,
        accelerator_time=_gpu_hours(20.0),
        restarts=1,
        failures=1,
    )
