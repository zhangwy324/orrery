"""What work costs at target scale: the performance model's outputs, and its interface.

Every Value a cost output holds is Modeled (T9-D5). A breakdown's parts are exposed time,
so they add up to its ``total`` (T9-D3); finer detail, such as communication split by
collective, lives in each Value's derivation rather than in fields (T9-D4).
"""

import math
from collections.abc import Sequence
from typing import Protocol, Self

from pydantic import Field, model_validator

from orrery.common.contracts.hardware import ClusterSpec, Placement
from orrery.common.contracts.host import Calibration
from orrery.common.contracts.workload import BatchState, ModelSpec, ParallelPlan, ServingLayout
from orrery.common.core import Contract, Dimension, Provenance, Unit, Value, convert

SUM_TOLERANCE = 1e-9
"""How far, relative to the total, a breakdown's parts may sum from its ``total``."""


def check_modeled(value: Value, dimension: Dimension, what: str, *, positive: bool = False) -> None:
    """Refuse ``value`` unless it is Modeled, measures ``dimension`` and is not negative."""
    if value.provenance is not Provenance.MODELED:
        raise ValueError(f"{what} must be modeled, not {value.provenance}")
    if value.unit.dimension is not dimension:
        raise ValueError(f"{what} must measure {dimension}, not {value.unit.value!r}")
    if value.magnitude < 0 or (positive and value.magnitude == 0):
        raise ValueError(f"{what} must be {'positive' if positive else 'non-negative'}")


def check_sum(total: Value, parts: Sequence[Value], what: str) -> None:
    """Refuse ``total`` unless it equals the sum of ``parts``, in its own unit."""
    summed = math.fsum(convert(p.magnitude, p.unit, total.unit) for p in parts)
    if abs(summed - total.magnitude) > SUM_TOLERANCE * abs(total.magnitude):
        raise ValueError(
            f"{what} total {total.magnitude:g} {total.unit.value} is not the sum of its parts, "
            f"{summed:g}"
        )


def check_fraction(value: Value, what: str) -> None:
    """Refuse ``value`` unless it is a Modeled ratio in (0, 1]."""
    check_modeled(value, Dimension.RATIO, what, positive=True)
    if convert(value.magnitude, value.unit, Unit.ONE) > 1:
        raise ValueError(f"{what} must be at most 1")


class StepCost(Contract):
    """One optimizer step of a training job on its placement (ARCHITECTURE §5.2).

    ``compute``, ``communication`` (the part not overlapped with compute), ``bubble``
    (pipeline idle time) and ``optimizer`` are times that add up to ``total``. ``mfu`` is
    model FLOP per second over the placement's peak at the plan's precision, in (0, 1].
    """

    compute: Value
    communication: Value
    bubble: Value
    optimizer: Value
    total: Value
    mfu: Value

    @property
    def parts(self) -> tuple[Value, ...]:
        """The parts that add up to ``total``, in field order."""
        return (self.compute, self.communication, self.bubble, self.optimizer)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        for name in ("compute", "communication", "bubble", "optimizer"):
            check_modeled(getattr(self, name), Dimension.TIME, f"step {name}")
        check_modeled(self.total, Dimension.TIME, "step total", positive=True)
        check_sum(self.total, self.parts, "step")
        check_fraction(self.mfu, "MFU")
        return self


class RunEstimate(Contract):
    """A whole training run, failure-free: ``steps`` steps of ``step`` (T9-D6).

    No checkpoint stalls, failures or queueing; the lab adds those as goodput. ``time`` is
    ``steps`` times the step's total; ``accelerator_time`` is accelerator time (GPU-s or GPU-h);
    ``flop`` is the model FLOP of the whole run; ``throughput`` is tokens per second.
    """

    step: StepCost
    steps: int = Field(ge=1)
    time: Value
    accelerator_time: Value
    flop: Value
    throughput: Value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_modeled(self.time, Dimension.TIME, "run time", positive=True)
        check_modeled(
            self.accelerator_time, Dimension.ACCELERATOR_TIME, "accelerator time", positive=True
        )
        check_modeled(self.flop, Dimension.COMPUTE, "run FLOP", positive=True)
        check_modeled(self.throughput, Dimension.TOKEN_RATE, "throughput", positive=True)
        steps_time = self.steps * convert(
            self.step.total.magnitude, self.step.total.unit, self.time.unit
        )
        if abs(steps_time - self.time.magnitude) > SUM_TOLERANCE * self.time.magnitude:
            raise ValueError(
                f"run time {self.time.magnitude:g} {self.time.unit.value} is not "
                f"{self.steps} steps of the step's total, {steps_time:g}"
            )
        return self


class StageMemory(Contract):
    """What one accelerator of one pipeline stage holds at its peak (T9-D7).

    ``parameters``, ``gradients``, ``optimizer_state``, ``activations`` and ``workspace``
    are amounts of data that add up to ``total``. Stages count from 0, the first.
    """

    stage: int = Field(ge=0)
    parameters: Value
    gradients: Value
    optimizer_state: Value
    activations: Value
    workspace: Value
    total: Value

    @property
    def parts(self) -> tuple[Value, ...]:
        """The parts that add up to ``total``, in field order."""
        return (
            self.parameters,
            self.gradients,
            self.optimizer_state,
            self.activations,
            self.workspace,
        )

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        for name in ("parameters", "gradients", "optimizer_state", "activations", "workspace"):
            check_modeled(getattr(self, name), Dimension.DATA, f"stage {self.stage} {name}")
        check_modeled(self.total, Dimension.DATA, f"stage {self.stage} total", positive=True)
        check_sum(self.total, self.parts, f"stage {self.stage} memory")
        return self


class MemoryReport(Contract):
    """Memory per accelerator for each pipeline stage of a plan, and what one can hold.

    ``stages`` lists every stage once, in order from 0. ``capacity`` is the memory one
    accelerator offers a job: its memory less what the runtime keeps, so it is Modeled.
    ``peak`` is the stage that needs the most; the plan ``fits`` if that is within
    ``capacity``.
    """

    stages: tuple[StageMemory, ...] = Field(min_length=1)
    capacity: Value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        numbers = [s.stage for s in self.stages]
        if numbers != list(range(len(numbers))):
            raise ValueError(f"stages must be numbered 0 to {len(numbers) - 1} in order")
        check_modeled(self.capacity, Dimension.DATA, "capacity", positive=True)
        return self

    @property
    def peak(self) -> StageMemory:
        """The stage that needs the most memory; the first of them on a tie."""
        return max(self.stages, key=lambda s: convert(s.total.magnitude, s.total.unit, Unit.B))

    @property
    def fits(self) -> bool:
        """Whether every stage's total is within ``capacity``."""
        total = self.peak.total
        return convert(total.magnitude, total.unit, Unit.B) <= convert(
            self.capacity.magnitude, self.capacity.unit, Unit.B
        )


class CheckpointCost(Contract):
    """Writing one training checkpoint to the cluster's storage, and reading it back (T9-D8).

    ``size`` is the whole checkpoint, every rank's share together; ``save`` is the time
    training stalls while it is written; ``load`` the time a restart from it spends reading it.
    Asynchronous checkpointing, which stalls training less, comes later.
    """

    size: Value
    save: Value
    load: Value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_modeled(self.size, Dimension.DATA, "checkpoint size", positive=True)
        check_modeled(self.save, Dimension.TIME, "checkpoint save", positive=True)
        check_modeled(self.load, Dimension.TIME, "checkpoint load", positive=True)
        return self


class ServingIterationCost(Contract):
    """The time one serving iteration takes: a forward pass over a batch (T9-D25).

    ``compute`` is the forward pass on the replica's accelerators, bound by whichever of
    math or memory traffic is slower (the derivation says which); ``communication`` the
    collectives it does not hide. They add up to ``total``.
    """

    compute: Value
    communication: Value
    total: Value

    @property
    def parts(self) -> tuple[Value, Value]:
        """The parts that add up to ``total``."""
        return (self.compute, self.communication)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        for name, part in zip(("compute", "communication"), self.parts, strict=True):
            check_modeled(part, Dimension.TIME, f"serving {name}")
        check_modeled(self.total, Dimension.TIME, "serving total", positive=True)
        check_sum(self.total, self.parts, "serving iteration")
        return self


class ServingMemory(Contract):
    """What one serving replica holds: its weights, and the KV cache that fits beside them.

    ``weights``, ``kv_cache_per_token`` and ``capacity`` are per accelerator: the weights
    the most loaded one holds, the KV-cache bytes one token takes on it (each token's keys
    and values spread over every accelerator of the replica), and the memory it offers,
    less the runtime's reserve. ``kv_tokens`` is how many tokens' keys and values the
    replica can cache at once, a whole count that may be 0. The weights and those tokens
    must fit within ``capacity``; a model may keep more aside, such as activation
    workspace (T43-D2).
    """

    weights: Value
    kv_cache_per_token: Value
    capacity: Value
    kv_tokens: Value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_modeled(self.weights, Dimension.DATA, "serving weights", positive=True)
        check_modeled(self.kv_cache_per_token, Dimension.DATA, "KV cache per token", positive=True)
        check_modeled(self.capacity, Dimension.DATA, "serving capacity", positive=True)
        check_modeled(self.kv_tokens, Dimension.TOKENS, "KV tokens")
        tokens = convert(self.kv_tokens.magnitude, self.kv_tokens.unit, Unit.TOKENS)
        if tokens != math.floor(tokens):
            raise ValueError(f"KV tokens must be a whole count, not {tokens!r}")
        held = convert(self.weights.magnitude, self.weights.unit, Unit.B) + tokens * convert(
            self.kv_cache_per_token.magnitude, self.kv_cache_per_token.unit, Unit.B
        )
        capacity = convert(self.capacity.magnitude, self.capacity.unit, Unit.B)
        if held > capacity * (1 + SUM_TOLERANCE):
            raise ValueError(
                f"the weights and {tokens:g} KV tokens take {held:g} B, more than the "
                f"capacity, {capacity:g} B"
            )
        return self


class PerformanceModel(Protocol):
    """What the lab asks of the performance model (T9-D1): box 2 and the fake provide it.

    Every method is pure: equal inputs give equal outputs (ARCHITECTURE P6).
    """

    def training_step(
        self,
        model: ModelSpec,
        plan: ParallelPlan,
        cluster: ClusterSpec,
        placement: Placement,
        calibration: Calibration,
    ) -> StepCost:
        """The cost of one optimizer step of ``plan`` on ``placement``."""
        ...

    def training_run(
        self,
        model: ModelSpec,
        plan: ParallelPlan,
        cluster: ClusterSpec,
        placement: Placement,
        calibration: Calibration,
        tokens: Value,
    ) -> RunEstimate:
        """A failure-free run of at least ``tokens`` training tokens."""
        ...

    def memory(self, model: ModelSpec, plan: ParallelPlan, cluster: ClusterSpec) -> MemoryReport:
        """Memory per accelerator for each of ``plan``'s pipeline stages on ``cluster``."""
        ...

    def checkpoint(
        self, model: ModelSpec, plan: ParallelPlan, cluster: ClusterSpec
    ) -> CheckpointCost:
        """Saving and loading a checkpoint of ``model``, trained under ``plan``, on ``cluster``."""
        ...

    def serving_iteration(
        self,
        model: ModelSpec,
        batch: BatchState,
        layout: ServingLayout,
        cluster: ClusterSpec,
        calibration: Calibration,
    ) -> ServingIterationCost:
        """One serving iteration of ``batch`` on a replica of ``model`` laid out as ``layout``.

        It does not check that the batch's tokens fit the KV cache: the caller keeps them
        within ``serving_memory``'s ``kv_tokens``.
        """
        ...

    def serving_memory(
        self, model: ModelSpec, layout: ServingLayout, cluster: ClusterSpec
    ) -> ServingMemory:
        """The weights and KV cache a replica of ``model`` laid out as ``layout`` holds."""
        ...
