"""A stand-in performance model: plausible, deterministic, and simple (T9-D10).

It sizes a model from its config, prices a step at about 6 FLOP per active parameter per
token at a fixed fraction of peak, and adds communication, bubble and optimizer time by
rules of thumb. Memory is mixed-precision Adam's bytes per parameter, sharded by the plan,
plus activations per micro-batch in flight; a checkpoint is its weights and optimizer
state over the storage's bandwidth; a serving iteration is a roofline over its FLOP and
the weights and KV cache it reads; a serving replica caches as many tokens as fit beside
its weights. Every derivation says "fake". Boxes build and
test against it until box 2's real model replaces it behind the same ``PerformanceModel``
protocol.
"""

import math
from dataclasses import dataclass

from orrery.common.contracts.cost import (
    CheckpointCost,
    MemoryReport,
    RunEstimate,
    ServingIterationCost,
    ServingMemory,
    StageMemory,
    StepCost,
)
from orrery.common.contracts.hardware import ClusterSpec, Placement
from orrery.common.contracts.host import Calibration
from orrery.common.contracts.workload import (
    BatchState,
    FactoryModel,
    HuggingFaceModel,
    KnobRole,
    ModelSpec,
    ParallelPlan,
    Precision,
    Recompute,
    ServingLayout,
)
from orrery.common.core import (
    Derivation,
    Dimension,
    FrozenJson,
    FrozenMap,
    Provenance,
    Unit,
    Value,
    convert,
)

FAKE_EFFICIENCY = 0.5
"""The fraction of peak compute, and of memory bandwidth, the fake's work runs at."""
FAKE_BAND = 0.2
"""The fake's band: every Value it returns spans ±20% (PRD §6's training target)."""
_SOURCE = "fake performance model (orrery.common.FakePerformanceModel)"
_COLLECTIVE_SHARE = 0.05
"""Exposed communication per parallel dimension in use, as a share of compute."""


_PARAMETER_BYTES = 2
_GRADIENT_BYTES = 2
_OPTIMIZER_STATE_BYTES = 12
"""Mixed-precision Adam: BF16 weights and gradients; FP32 master weights and two moments."""
# Activation bytes kept per token per hidden unit per layer for the backward pass, from
# Korthikanti et al., 2022 ("Reducing Activation Recomputation in Large Transformer
# Models"): 10 bytes tensor parallelism does not split without sequence parallelism, and
# 24 it does. Attention is taken as fused (flash attention), which keeps none of the
# paper's 5 * heads * sequence / width bytes of attention scores, so selective
# recomputation, which drops just those, keeps as much as none. Full recomputation keeps
# only each layer's 2-byte input.
_UNSPLIT_ACTIVATION_BYTES = 10
_SPLIT_ACTIVATION_BYTES = 24
_FULL_RECOMPUTE_BYTES = 2
_STORED_BYTES = {
    Precision.FP32: 4,
    Precision.BF16: 2,
    Precision.FP16: 2,
    Precision.FP8: 1,
    Precision.INT8: 1,
    Precision.INT4: 0.5,
    Precision.FP4: 0.5,
}
"""Bytes a stored element takes at each storage precision (TF32 is not one)."""
_CHECKPOINT_BYTES = 14
"""A checkpoint holds 2-byte weights and Adam's 12 bytes of state per parameter, no gradients."""
_WORKSPACE_SHARE = 0.05
"""Temporary buffers and fragmentation, as a share of the rest of a stage's memory."""
_RUNTIME_RESERVE = 0.05
"""The share of an accelerator's memory the runtime (CUDA context, NCCL buffers) keeps."""


@dataclass(frozen=True)
class _Shape:
    parameters: float
    active_parameters: float
    width: int
    depth: int
    kv_width: float
    embedding: float
    """One of the input embedding and the output head."""
    dense_per_layer: float
    """Parameters each layer holds once (attention, and a dense model's MLP)."""
    experts_per_layer: float
    """Expert MLP parameters per layer, all experts, which expert parallelism splits."""


def _int(config: FrozenMap[FrozenJson], key: str, default: int | None = None) -> int:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"the fake performance model needs a positive integer {key!r}")
    return value


def _shape(
    width: int, depth: int, ffn: int, vocab: int, experts: int, active: int, kv: float
) -> _Shape:
    attention = 2 * width * width + 2 * width * width * kv
    mlp = 3 * width * ffn
    embedding = vocab * width
    moe = experts > 1
    return _Shape(
        parameters=depth * (attention + experts * mlp) + 2 * embedding,
        active_parameters=depth * (attention + active * mlp) + 2 * embedding,
        width=width,
        depth=depth,
        kv_width=width * kv,
        embedding=embedding,
        dense_per_layer=attention + (0 if moe else mlp),
        experts_per_layer=experts * mlp if moe else 0,
    )


def _size(model: ModelSpec) -> _Shape:
    if isinstance(model, HuggingFaceModel):
        if not isinstance(model.config, FrozenMap):
            raise ValueError("the fake performance model cannot size a model given by hub id")
        c = model.config
        if "num_local_experts" not in c and any("expert" in key for key in c):
            raise ValueError(
                "the fake performance model sizes mixture-of-experts configs only by "
                "num_local_experts and num_experts_per_tok"
            )
        width = _int(c, "hidden_size")
        heads = _int(c, "num_attention_heads")
        return _shape(
            width=width,
            depth=_int(c, "num_hidden_layers"),
            ffn=_int(c, "intermediate_size", 4 * width),
            vocab=_int(c, "vocab_size"),
            experts=_int(c, "num_local_experts", 1),
            active=_int(c, "num_experts_per_tok", 1),
            kv=_int(c, "num_key_value_heads", heads) / heads,
        )
    assert isinstance(model, FactoryModel)
    c = model.config
    assert isinstance(c, FrozenMap)
    knobs = {knob.role: knob.key for knob in model.scaling_knobs}
    for needed in (KnobRole.WIDTH, KnobRole.DEPTH, KnobRole.VOCAB):
        if needed not in knobs:
            raise ValueError(f"the fake performance model needs a {needed} scaling knob")
    width = _int(c, knobs[KnobRole.WIDTH])
    experts = _int(c, knobs[KnobRole.EXPERTS]) if KnobRole.EXPERTS in knobs else 1
    return _shape(
        width=width,
        depth=_int(c, knobs[KnobRole.DEPTH]),
        ffn=_int(c, knobs[KnobRole.FFN]) if KnobRole.FFN in knobs else 4 * width,
        vocab=_int(c, knobs[KnobRole.VOCAB]),
        experts=experts,
        active=experts,
        kv=1.0,
    )


def _updated_bytes(stage: StageMemory) -> float:
    """The bytes an optimizer step reads and writes on one of ``stage``'s accelerators."""
    return math.fsum(
        convert(v.magnitude, v.unit, Unit.B)
        for v in (stage.parameters, stage.gradients, stage.optimizer_state)
    )


def _held(dense: float, experts: float, plan: ParallelPlan, zero_stage: int) -> float:
    """Parameters' worth of a state one accelerator holds: all of it, or its ZeRO shard.

    ZeRO stage 1 shards optimizer state, 2 gradients too, 3 parameters too, over the ranks
    holding the same parameters: DP x CP for dense ones, a factor EP fewer for experts.
    """
    if plan.zero_stage < zero_stage:
        return dense + experts
    replicas = plan.data_parallel_size * plan.context_parallel_size
    return dense / replicas + experts / (replicas // plan.expert_model_parallel_size)


def _step_flop(shape: _Shape, plan: ParallelPlan) -> float:
    return 6 * shape.active_parameters * plan.tokens_per_step


def _modeled(
    magnitude: float, unit: Unit, formula: str, *, exact: bool = False, **inputs: Value
) -> Value:
    """A Modeled Value banded by ``FAKE_BAND``, or with no band if ``exact`` arithmetic."""
    return _modeled_from(magnitude, unit, formula, inputs, exact=exact)


def _modeled_from(
    magnitude: float, unit: Unit, formula: str, inputs: dict[str, Value], *, exact: bool = False
) -> Value:
    band = None if exact else ((1 - FAKE_BAND) * magnitude, (1 + FAKE_BAND) * magnitude)
    return Value(
        magnitude=magnitude,
        unit=unit,
        provenance=Provenance.MODELED,
        band=band,
        derivation=Derivation(formula=f"fake: {formula}", inputs=FrozenMap(inputs), source=_SOURCE),
    )


def fake_parameter_count(model: ModelSpec) -> Value:
    """``model``'s parameter count as the fake sizes it: a Modeled count, in unit 1.

    Every weight matrix, experts included and norms left out, with an output head apart
    from the embedding even when the config sets ``tie_word_embeddings``. Box 2 traces it
    for real; the resolver's fixtures take it from here (T12-D7).
    """
    return _modeled(_size(model).parameters, Unit.ONE, "parameters from the config", exact=True)


class FakePerformanceModel:
    """A ``PerformanceModel`` for building and testing against before box 2 exists.

    It refuses what it cannot price: a model given by hub id (no config to size), a
    factory model without width, depth and vocab knobs, a placement that is not on the
    cluster or does not hold the plan's world size, layers that do not split evenly over
    the pipeline stages, and a training precision the accelerator has no peak for. For
    serving it refuses a layout larger than the cluster, expert parallelism on a dense
    model, and weights that do not fit the layout's accelerators. The calibration
    is accepted and not read: the fake runs at a fixed efficiency (``FAKE_EFFICIENCY``).
    """

    def training_step(
        self,
        model: ModelSpec,
        plan: ParallelPlan,
        cluster: ClusterSpec,
        placement: Placement,
        calibration: Calibration,
    ) -> StepCost:
        shape = _size(model)
        cluster.check(placement)
        if placement.accelerator_count != plan.world_size:
            raise ValueError(
                f"the placement holds {placement.accelerator_count} accelerators, "
                f"the plan needs {plan.world_size}"
            )
        accelerator = cluster.node.accelerator
        peak = accelerator.peak(plan.precision)
        if plan.precision.is_integer or peak is None:
            raise ValueError(f"the fake has no {plan.precision} FLOP peak for {accelerator.name}")
        world = plan.world_size
        step_flop = _step_flop(shape, plan)
        flop = _modeled(step_flop, Unit.FLOP, "6 * active_parameters * tokens_per_step", exact=True)
        placement_peak = _modeled(
            world * convert(peak.magnitude, peak.unit, Unit.FLOP_PER_S),
            Unit.FLOP_PER_S,
            "world_size * peak",
            exact=True,
            peak=peak,
        )
        compute_s = step_flop / (FAKE_EFFICIENCY * placement_peak.magnitude)
        compute = _modeled(
            compute_s,
            Unit.S,
            f"flop / ({FAKE_EFFICIENCY} * placement_peak)",
            flop=flop,
            placement_peak=placement_peak,
        )
        sizes = {
            "tensor_parallel": plan.tensor_model_parallel_size,
            "pipeline_parallel": plan.pipeline_model_parallel_size,
            "context_parallel": plan.context_parallel_size,
            "expert_parallel": plan.expert_model_parallel_size,
            "data_parallel": plan.data_parallel_size,
        }
        collectives = {
            name: _modeled(
                _COLLECTIVE_SHARE * compute_s,
                Unit.S,
                f"{_COLLECTIVE_SHARE} * compute",
                compute=compute,
            )
            for name, size in sizes.items()
            if size > 1
        }
        communication = _modeled_from(
            math.fsum(v.magnitude for v in collectives.values()),
            Unit.S,
            " + ".join(collectives) or "no parallel dimension in use",
            collectives,
        )
        pp = plan.pipeline_model_parallel_size
        microbatches = plan.gradient_accumulation_steps * plan.virtual_pipeline_model_parallel_size
        busy = compute_s + communication.magnitude
        bubble = _modeled(
            (pp - 1) / microbatches * busy,
            Unit.S,
            "(pipeline_stages - 1) / (microbatches * virtual_stages) * (compute + communication)",
            compute=compute,
            communication=communication,
        )
        # The optimizer step reads and writes every state its accelerator holds, so the
        # busiest stage's parameters, gradients and optimizer state over memory bandwidth.
        peak = max(self.memory(model, plan, cluster).stages, key=_updated_bytes)
        bandwidth = accelerator.memory_bandwidth
        optimizer = _modeled_from(
            _updated_bytes(peak) / convert(bandwidth.magnitude, bandwidth.unit, Unit.B_PER_S),
            Unit.S,
            "(parameters + gradients + optimizer_state) / memory_bandwidth, busiest stage",
            {
                "parameters": peak.parameters,
                "gradients": peak.gradients,
                "optimizer_state": peak.optimizer_state,
                "memory_bandwidth": bandwidth,
            },
        )
        parts = (compute, communication, bubble, optimizer)
        total_s = math.fsum(v.magnitude for v in parts)
        total = _modeled(
            total_s,
            Unit.S,
            "compute + communication + bubble + optimizer",
            compute=compute,
            communication=communication,
            bubble=bubble,
            optimizer=optimizer,
        )
        mfu = _modeled(
            step_flop / (total_s * placement_peak.magnitude),
            Unit.ONE,
            "flop / (total * placement_peak)",
            flop=flop,
            total=total,
            placement_peak=placement_peak,
        )
        return StepCost(
            compute=compute,
            communication=communication,
            bubble=bubble,
            optimizer=optimizer,
            total=total,
            mfu=mfu,
        )

    def training_run(
        self,
        model: ModelSpec,
        plan: ParallelPlan,
        cluster: ClusterSpec,
        placement: Placement,
        calibration: Calibration,
        tokens: Value,
    ) -> RunEstimate:
        if tokens.unit.dimension is not Dimension.TOKENS or tokens.magnitude <= 0:
            raise ValueError("a run's tokens must be a positive count of tokens")
        step = self.training_step(model, plan, cluster, placement, calibration)
        steps = math.ceil(
            convert(tokens.magnitude, tokens.unit, Unit.TOKENS) / plan.tokens_per_step
        )
        time_s = steps * step.total.magnitude
        time = _modeled(time_s, Unit.S, "steps * step_total", step_total=step.total)
        return RunEstimate(
            step=step,
            steps=steps,
            time=time,
            accelerator_time=_modeled(
                time_s * plan.world_size, Unit.GPU_S, "time * world_size", time=time
            ),
            flop=_modeled(
                steps * _step_flop(_size(model), plan),
                Unit.FLOP,
                "steps * 6 * active_parameters * tokens_per_step",
            ),
            throughput=_modeled(
                steps * plan.tokens_per_step / time_s,
                Unit.TOKENS_PER_S,
                "steps * tokens_per_step / time",
                time=time,
            ),
        )

    def memory(self, model: ModelSpec, plan: ParallelPlan, cluster: ClusterSpec) -> MemoryReport:
        shape = _size(model)
        tp = plan.tensor_model_parallel_size
        pp = plan.pipeline_model_parallel_size
        ep = plan.expert_model_parallel_size
        if shape.depth % pp:
            raise ValueError(f"{shape.depth} layers do not split evenly over {pp} stages")
        layers = shape.depth // pp
        tokens = plan.micro_batch_size * plan.seq_length / plan.context_parallel_size
        sp = plan.sequence_parallel
        if plan.recompute_granularity is Recompute.FULL:
            per_token = _FULL_RECOMPUTE_BYTES / (tp if sp else 1)
        else:
            unsplit = _UNSPLIT_ACTIVATION_BYTES / (tp if sp else 1)
            per_token = unsplit + _SPLIT_ACTIVATION_BYTES / tp
        per_layer = tokens * shape.width * per_token
        microbatches = plan.gradient_accumulation_steps
        stages: list[StageMemory] = []
        for stage in range(pp):
            embeddings = (stage == 0) + (stage == pp - 1)
            dense = (layers * shape.dense_per_layer + embeddings * shape.embedding) / tp
            experts = layers * shape.experts_per_layer / (tp * ep)
            in_flight = min(pp - stage, microbatches)
            parameters = _modeled(
                _PARAMETER_BYTES * _held(dense, experts, plan, 3),
                Unit.B,
                "2 bytes * parameters held",
                exact=True,
            )
            gradients = _modeled(
                _GRADIENT_BYTES * _held(dense, experts, plan, 2),
                Unit.B,
                "2 bytes * gradients held",
                exact=True,
            )
            optimizer_state = _modeled(
                _OPTIMIZER_STATE_BYTES * _held(dense, experts, plan, 1),
                Unit.B,
                "12 bytes * optimizer state held",
                exact=True,
            )
            activations = _modeled(
                per_layer * layers * in_flight,
                Unit.B,
                "bytes per layer * layers * micro-batches in flight",
            )
            rest = (parameters, gradients, optimizer_state, activations)
            rest_bytes = math.fsum(v.magnitude for v in rest)
            workspace = _modeled(
                _WORKSPACE_SHARE * rest_bytes, Unit.B, f"{_WORKSPACE_SHARE} * the rest"
            )
            total = _modeled_from(
                rest_bytes + workspace.magnitude,
                Unit.B,
                "parameters + gradients + optimizer_state + activations + workspace",
                {
                    "parameters": parameters,
                    "gradients": gradients,
                    "optimizer_state": optimizer_state,
                    "activations": activations,
                    "workspace": workspace,
                },
            )
            stages.append(
                StageMemory(
                    stage=stage,
                    parameters=parameters,
                    gradients=gradients,
                    optimizer_state=optimizer_state,
                    activations=activations,
                    workspace=workspace,
                    total=total,
                )
            )
        memory = cluster.node.accelerator.memory
        capacity = _modeled(
            (1 - _RUNTIME_RESERVE) * convert(memory.magnitude, memory.unit, Unit.B),
            Unit.B,
            f"(1 - {_RUNTIME_RESERVE}) * memory",
            exact=True,
            memory=memory,
        )
        return MemoryReport(stages=tuple(stages), capacity=capacity)

    def checkpoint(
        self, model: ModelSpec, plan: ParallelPlan, cluster: ClusterSpec
    ) -> CheckpointCost:
        # Every rank writes its shard at once at the storage's aggregate bandwidth. A
        # simplification box 2 should not copy: the fake does not read the plan, so a
        # one-node job writes as fast as the whole fleet, where its nodes' links bound it.
        size = _modeled(
            _CHECKPOINT_BYTES * _size(model).parameters,
            Unit.B,
            f"{_CHECKPOINT_BYTES} bytes * parameters",
            exact=True,
        )
        storage = cluster.storage

        def over(bandwidth: Value, name: str) -> Value:
            rate = convert(bandwidth.magnitude, bandwidth.unit, Unit.B_PER_S)
            return _modeled_from(
                size.magnitude / rate,
                Unit.S,
                f"size / storage_{name}",
                {"size": size, f"storage_{name}": bandwidth},
            )

        return CheckpointCost(
            size=size,
            save=over(storage.write_bandwidth, "write_bandwidth"),
            load=over(storage.read_bandwidth, "read_bandwidth"),
        )

    def serving_iteration(
        self,
        model: ModelSpec,
        batch: BatchState,
        layout: ServingLayout,
        cluster: ClusterSpec,
        calibration: Calibration,
    ) -> ServingIterationCost:
        shape = _size(model)
        accelerator = cluster.node.accelerator
        # Refuses a layout that cannot run, or whose weights do not fit.
        self.serving_memory(model, layout, cluster)
        weights = shape.parameters * _STORED_BYTES[layout.weight_precision]
        # Weights with no peak of their own (integer, or a format the accelerator lacks)
        # are weight-only quantized: dequantized to BF16 to compute.
        precision = layout.weight_precision
        if precision.is_integer or accelerator.peak(precision) is None:
            precision = Precision.BF16
        peak = accelerator.peak(precision)
        if peak is None:
            raise ValueError(f"the fake has no bf16 FLOP peak for {accelerator.name}")
        # Linear layers take 2 FLOP per active parameter per new token; attention 4 per
        # hidden unit per layer per (new, attended) pair, causal within the new tokens.
        pairs = math.fsum(
            s.new_tokens * (s.cached_tokens + (s.new_tokens + 1) / 2) for s in batch.sequences
        )
        flop = _modeled(
            2 * shape.active_parameters * batch.new_tokens + 4 * shape.depth * shape.width * pairs,
            Unit.FLOP,
            "2 * active_parameters * new_tokens + 4 * layers * width * attended_pairs",
            exact=True,
        )
        # Every weight is read once an iteration; keys and values are read for every
        # cached and new token.
        kv_tokens = batch.cached_tokens + batch.new_tokens
        moved = _modeled(
            weights
            + 2
            * shape.depth
            * shape.kv_width
            * kv_tokens
            * _STORED_BYTES[layout.kv_cache_precision],
            Unit.B,
            "parameters * weight_bytes + 2 * layers * kv_width * kv_tokens * kv_bytes",
            exact=True,
        )
        # Tensor parallelism splits each layer's work; pipeline stages run one after
        # another for one batch, so they do not shorten an iteration.
        tp = layout.tensor_parallel_size
        math_s = flop.magnitude / (
            tp * FAKE_EFFICIENCY * convert(peak.magnitude, peak.unit, Unit.FLOP_PER_S)
        )
        bandwidth = accelerator.memory_bandwidth
        memory_s = moved.magnitude / (
            tp * FAKE_EFFICIENCY * convert(bandwidth.magnitude, bandwidth.unit, Unit.B_PER_S)
        )
        bound = "math" if math_s >= memory_s else "memory"
        compute = _modeled_from(
            max(math_s, memory_s),
            Unit.S,
            f"max(flop / (tp * {FAKE_EFFICIENCY} * peak), "
            f"bytes / (tp * {FAKE_EFFICIENCY} * memory_bandwidth)): {bound}-bound",
            {"flop": flop, "bytes": moved, "peak": peak, "memory_bandwidth": bandwidth},
        )
        sizes = {
            "tensor_parallel": tp,
            "pipeline_parallel": layout.pipeline_parallel_size,
            "expert_parallel": layout.expert_parallel_size,
        }
        collectives = {
            name: _modeled(
                _COLLECTIVE_SHARE * compute.magnitude,
                Unit.S,
                f"{_COLLECTIVE_SHARE} * compute",
                compute=compute,
            )
            for name, size in sizes.items()
            if size > 1
        }
        communication = _modeled_from(
            math.fsum(v.magnitude for v in collectives.values()),
            Unit.S,
            " + ".join(collectives) or "no parallel dimension in use",
            collectives,
        )
        total = _modeled(
            compute.magnitude + communication.magnitude,
            Unit.S,
            "compute + communication",
            compute=compute,
            communication=communication,
        )
        return ServingIterationCost(compute=compute, communication=communication, total=total)

    def serving_memory(
        self, model: ModelSpec, layout: ServingLayout, cluster: ClusterSpec
    ) -> ServingMemory:
        shape = _size(model)
        accelerator = cluster.node.accelerator
        if layout.accelerators > cluster.accelerator_count:
            raise ValueError(
                f"the layout needs {layout.accelerators} accelerators, "
                f"the cluster has {cluster.accelerator_count}"
            )
        if layout.expert_parallel_size > 1 and shape.experts_per_layer == 0:
            raise ValueError("expert parallelism needs a mixture-of-experts model")
        # Every weight and every token's keys and values split evenly over the replica's
        # accelerators: layers over the pipeline stages, heads over the tensor-parallel
        # ranks. Simplifications box 2 should not copy: the first and last stages also hold
        # the embedding and the head, and KV heads fewer than the TP ranks are replicated.
        count = layout.accelerators
        weights = _modeled(
            shape.parameters * _STORED_BYTES[layout.weight_precision] / count,
            Unit.B,
            "parameters * weight_bytes / (tp * pp)",
            exact=True,
        )
        per_token = _modeled(
            2 * shape.depth * shape.kv_width * _STORED_BYTES[layout.kv_cache_precision] / count,
            Unit.B,
            "2 * layers * kv_width * kv_bytes / (tp * pp)",
            exact=True,
        )
        memory = accelerator.memory
        capacity = _modeled(
            (1 - _RUNTIME_RESERVE) * convert(memory.magnitude, memory.unit, Unit.B),
            Unit.B,
            f"(1 - {_RUNTIME_RESERVE}) * memory",
            exact=True,
            memory=memory,
        )
        free = capacity.magnitude - weights.magnitude
        if free < 0:
            raise ValueError(
                f"the weights take {weights.magnitude / 2**30:.1f} GiB an accelerator, "
                f"more than {accelerator.name}'s usable memory"
            )
        kv_tokens = _modeled(
            math.floor(free / per_token.magnitude),
            Unit.TOKENS,
            "floor((capacity - weights) / kv_cache_per_token)",
            exact=True,
            capacity=capacity,
            weights=weights,
            kv_cache_per_token=per_token,
        )
        return ServingMemory(
            weights=weights, kv_cache_per_token=per_token, capacity=capacity, kv_tokens=kv_tokens
        )
