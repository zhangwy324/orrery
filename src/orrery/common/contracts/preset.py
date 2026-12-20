"""A preset: a model, how long to train it, the cluster and the plan, each with its source."""

from typing import ClassVar, Self

from pydantic import Field, model_validator

from orrery.common.contracts.hardware import ClusterSpec, check_measure
from orrery.common.contracts.workload import (
    FactoryModel,
    HuggingFaceModel,
    KnobRole,
    ModelSpec,
    ParallelPlan,
)
from orrery.common.core import Contract, Dimension, Provenance, Value


def _max_context(model: ModelSpec) -> int | None:
    """The longest sequence the model's contract states it takes, or None if it states none."""
    match model:
        case HuggingFaceModel(config=dict() as config):
            value = config.get("max_position_embeddings")
        case FactoryModel(config=dict() as config, scaling_knobs=knobs):
            keys = [knob.key for knob in knobs if knob.role is KnobRole.CONTEXT]
            value = config.get(keys[0]) if keys else None
        case _:
            value = None
    # Only an integer states a maximum: a float or a bool is not parsed as one (P9).
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class Preset(Contract):
    """A whole training setup, self-contained so a consumer needs nothing else (T8-D10).

    Each part names where it came from: ``model_source``, ``cluster_source`` and
    ``plan_source``, and ``training_tokens`` through its own derivation; the tokens come
    from a catalogue or the user, so are Assumed. The plan is no larger than the cluster:
    its world size is at most the cluster's accelerator count, and its sequence length at
    most the model's maximum where the model states one as an integer (a Hugging Face
    config's ``max_position_embeddings``, or a factory config's value under its context
    knob). That bound is deliberately stricter than Megatron's, which enforces it only for
    learned absolute positions and only warns for rotary ones.
    Whether it really fits (TP within a node, layers per stage, memory) is the performance
    model's call.
    """

    __hash__: ClassVar[None]  # for pyright: its model may be unhashable (T21-D3)

    name: str = Field(min_length=1)
    model: ModelSpec
    model_source: str = Field(min_length=1)
    training_tokens: Value
    cluster: ClusterSpec
    cluster_source: str = Field(min_length=1)
    plan: ParallelPlan
    plan_source: str = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_measure(self.training_tokens, Dimension.TOKENS, "training tokens")
        if self.training_tokens.derivation is None or not self.training_tokens.derivation.source:
            raise ValueError("training tokens need a derivation naming their source")
        if self.training_tokens.provenance is not Provenance.ASSUMED:
            raise ValueError("training tokens are a catalogue figure or user input, so Assumed")
        if self.plan.world_size > self.cluster.accelerator_count:
            raise ValueError(
                f"the plan needs {self.plan.world_size} accelerators, but the cluster has "
                f"{self.cluster.accelerator_count}"
            )
        max_context = _max_context(self.model)
        if max_context is not None and self.plan.seq_length > max_context:
            raise ValueError(
                f"the plan's sequence length {self.plan.seq_length} exceeds the model's "
                f"maximum of {max_context}"
            )
        return self
