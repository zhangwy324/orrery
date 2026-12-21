"""A preset: a model, how long to train it, the cluster and the plan, each with its source."""

from typing import ClassVar, Self

from pydantic import model_validator

from orrery.common.contracts.hardware import ClusterSpec, check_measure
from orrery.common.contracts.workload import ModelSpec, ParallelPlan, max_context
from orrery.common.core import Contract, Dimension, NonBlank, Provenance, Value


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

    name: NonBlank
    model: ModelSpec
    model_source: NonBlank
    training_tokens: Value
    cluster: ClusterSpec
    cluster_source: NonBlank
    plan: ParallelPlan
    plan_source: NonBlank

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_measure(self.training_tokens, Dimension.TOKENS, "training tokens")
        derivation = self.training_tokens.derivation
        if derivation is None or derivation.source is None:
            raise ValueError("training tokens need a derivation naming their source")
        if self.training_tokens.provenance is not Provenance.ASSUMED:
            raise ValueError("training tokens are a catalogue figure or user input, so Assumed")
        if self.plan.world_size > self.cluster.accelerator_count:
            raise ValueError(
                f"the plan needs {self.plan.world_size} accelerators, but the cluster has "
                f"{self.cluster.accelerator_count}"
            )
        context = max_context(self.model)
        if context is not None and self.plan.seq_length > context:
            raise ValueError(
                f"the plan's sequence length {self.plan.seq_length} exceeds the model's "
                f"maximum of {context}"
            )
        return self
