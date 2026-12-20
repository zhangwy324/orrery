"""Common's contracts: the types that cross box boundaries (ARCHITECTURE §6)."""

from orrery.common.contracts import fixtures
from orrery.common.contracts.conformance import check_round_trip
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
from orrery.common.contracts.workload import (
    FactoryModel,
    FactoryRef,
    HfModelId,
    HuggingFaceModel,
    KnobRole,
    ModelSpec,
    ParallelPlan,
    Precision,
    Recompute,
    ScalingKnob,
)

__all__ = [
    "AcceleratorSpec",
    "ClusterSpec",
    "Component",
    "ComponentReliability",
    "FactoryModel",
    "FactoryRef",
    "FailureSpec",
    "HfModelId",
    "HuggingFaceModel",
    "KnobRole",
    "LinkSpec",
    "ModelSpec",
    "NetworkTier",
    "NodeSpec",
    "ParallelPlan",
    "PeakCompute",
    "Placement",
    "Precision",
    "Recompute",
    "ScalingKnob",
    "StorageSpec",
    "check_round_trip",
    "fixtures",
]
