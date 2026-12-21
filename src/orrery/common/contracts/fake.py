"""A stand-in performance model: plausible, deterministic, and simple (T9-D10).

It sizes a model from its config, prices a step at about 6 FLOP per active parameter per
token at a fixed fraction of peak, and adds communication, bubble and optimizer time by
rules of thumb. Every derivation says "fake". Boxes build and test against it until box 2's
real model replaces it behind the same ``PerformanceModel`` protocol.
"""

import math
from dataclasses import dataclass

from pydantic import JsonValue

from orrery.common.contracts.cost import RunEstimate, StepCost
from orrery.common.contracts.hardware import ClusterSpec, Placement
from orrery.common.contracts.host import Calibration
from orrery.common.contracts.workload import (
    FactoryModel,
    HuggingFaceModel,
    KnobRole,
    ModelSpec,
    ParallelPlan,
)
from orrery.common.core import Derivation, Dimension, FrozenMap, Provenance, Unit, Value, convert

FAKE_EFFICIENCY = 0.5
"""The fraction of peak compute the fake's compute runs at."""
FAKE_BAND = 0.2
"""The fake's band: every Value it returns spans ±20% (PRD §6's training target)."""
_SOURCE = "fake performance model (orrery.common.FakePerformanceModel)"
_COLLECTIVE_SHARE = 0.05
"""Exposed communication per parallel dimension in use, as a share of compute."""
_OPTIMIZER_BYTES_PER_PARAM = 16
"""Adam in mixed precision reads and writes about 16 bytes per parameter it updates."""


@dataclass(frozen=True)
class _Shape:
    parameters: float
    active_parameters: float


def _int(config: dict[str, JsonValue], key: str, default: int | None = None) -> int:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"the fake performance model needs a positive integer {key!r}")
    return value


def _shape(
    width: int, depth: int, ffn: int, vocab: int, experts: int, active: int, kv: float
) -> _Shape:
    attention = 2 * width * width + 2 * width * width * kv
    mlp = 3 * width * ffn
    embeddings = 2 * vocab * width
    return _Shape(
        parameters=depth * (attention + experts * mlp) + embeddings,
        active_parameters=depth * (attention + active * mlp) + embeddings,
    )


def _size(model: ModelSpec) -> _Shape:
    if isinstance(model, HuggingFaceModel):
        if not isinstance(model.config, dict):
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
    assert isinstance(c, dict)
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


class FakePerformanceModel:
    """A ``PerformanceModel`` for building and testing against before box 2 exists.

    It refuses what it cannot price: a model given by hub id (no config to size), a
    factory model without width, depth and vocab knobs, a placement that is not on the
    cluster or does not hold the plan's world size, and a precision the accelerator has no
    peak for. The calibration is accepted and not read: the fake runs at a fixed
    efficiency (``FAKE_EFFICIENCY``).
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
        # ZeRO shards the optimizer over the data-parallel ranks (with CP, as Megatron's
        # distributed optimizer does), so every accelerator holds 1 / world_size of it.
        if plan.zero_stage >= 1:
            shard = world
        else:
            shard = plan.tensor_model_parallel_size * pp * plan.expert_model_parallel_size
        bandwidth = accelerator.memory_bandwidth
        optimizer = _modeled(
            _OPTIMIZER_BYTES_PER_PARAM
            * shape.parameters
            / shard
            / convert(bandwidth.magnitude, bandwidth.unit, Unit.B_PER_S),
            Unit.S,
            f"{_OPTIMIZER_BYTES_PER_PARAM} * parameters / shards / memory_bandwidth",
            memory_bandwidth=bandwidth,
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
