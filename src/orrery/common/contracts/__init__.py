"""Common's contracts: the types that cross box boundaries (ARCHITECTURE §6)."""

from orrery.common.contracts import fixtures
from orrery.common.contracts.conformance import check_round_trip
from orrery.common.contracts.workload import (
    FactoryModel,
    FactoryRef,
    HuggingFaceModel,
    KnobRole,
    ModelSpec,
    ParallelPlan,
    Precision,
    Recompute,
    ScalingKnob,
)

__all__ = [
    "FactoryModel",
    "FactoryRef",
    "HuggingFaceModel",
    "KnobRole",
    "ModelSpec",
    "ParallelPlan",
    "Precision",
    "Recompute",
    "ScalingKnob",
    "check_round_trip",
    "fixtures",
]
