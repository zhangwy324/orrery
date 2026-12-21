"""Shared example contracts: the inputs every box's tests build on.

Each function builds a fresh instance. Published model shapes name the config they copy;
published hardware numbers cite their source, and the rest are labelled illustrative. All
hardware numbers are Assumed Values, and so is the calibration. The cost outputs are the
fake performance model's (``FakePerformanceModel``) on the preset, so they are Modeled.
The metric samples are illustrative, one of each provenance a serving metric carries.
The real jobs and the eval result are illustrative; the datasets' ids and licences are as
published on the Hugging Face Hub (FineWeb-Edu ODC-By 1.0, WikiText CC BY-SA 3.0).
"""

from orrery.common.contracts.cost import (
    CheckpointCost,
    MemoryReport,
    RunEstimate,
    ServingIterationCost,
    StepCost,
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
from orrery.common.contracts.fake import FakePerformanceModel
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
from orrery.common.contracts.runrecord import RunRecord, SoftwareVersions
from orrery.common.contracts.standard_metrics import GPU_UTILIZATION, TIME_TO_FIRST_TOKEN
from orrery.common.contracts.workload import (
    BatchState,
    HfModelId,
    HuggingFaceModel,
    ParallelPlan,
    Precision,
    SequenceState,
    ServingLayout,
)
from orrery.common.core import Derivation, FrozenMap, Provenance, RunId, Unit, Value, VirtualTime


def tiny_dense_model() -> HuggingFaceModel:
    """A Llama-style dense model of about 12M parameters, small enough to train on any host."""
    return HuggingFaceModel(
        config={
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


def large_dense_model() -> HuggingFaceModel:
    """A 70B dense model, shaped as Meta-Llama-3-70B's published ``config.json``."""
    return HuggingFaceModel(
        config={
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


def moe_model() -> HuggingFaceModel:
    """A mixture-of-experts model, shaped as Mixtral-8x7B-v0.1's published ``config.json``:
    8 experts, 2 per token."""
    return HuggingFaceModel(
        config={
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
    """The desktop preset as the profiler would report it.

    Numbers are Assumed from the parts' specs, not measured; the version strings are
    illustrative.
    """
    return HostProfile(
        cpu="AMD Ryzen 7 9700X 8-Core Processor",
        cpu_cores=8,
        memory=_assumed(32, Unit.GIB, _DESKTOP, formula=_BINARY),
        os="Windows-11",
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
        config={"model": "tiny-dense", "tokens": 240_000_000},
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
