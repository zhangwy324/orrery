"""A preset: a model, how long to train it, the cluster and the plan, each with its source."""

from typing import ClassVar, Self

from pydantic import Field, model_validator

from orrery.common.contracts.hardware import ClusterSpec, check_measure
from orrery.common.contracts.workload import ModelSpec, ParallelPlan
from orrery.common.core import Contract, Dimension, Provenance, Value


class Preset(Contract):
    """A whole training setup, self-contained so a consumer needs nothing else (T8-D10).

    Each part names where it came from: ``model_source``, ``cluster_source`` and
    ``plan_source``, and ``training_tokens`` through its own derivation; the tokens come
    from a catalogue or the user, so are Assumed. The plan is no larger than the cluster:
    its world size is at most the cluster's accelerator count. Whether it really fits (TP
    within a node, layers per stage, memory) is the performance model's call.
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
        return self
