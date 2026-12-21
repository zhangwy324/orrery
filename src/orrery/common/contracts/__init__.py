"""Common's contracts: the types that cross box boundaries (ARCHITECTURE §6)."""

from orrery.common.contracts import fixtures
from orrery.common.contracts.conformance import check_performance_model, check_round_trip
from orrery.common.contracts.cost import (
    CheckpointCost,
    MemoryReport,
    PerformanceModel,
    RunEstimate,
    StageMemory,
    StepCost,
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
from orrery.common.contracts.preset import Preset
from orrery.common.contracts.runrecord import RunRecord, SoftwareVersions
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
    "Calibration",
    "CheckpointCost",
    "ClusterSpec",
    "Component",
    "ComponentReliability",
    "EfficiencyCurve",
    "EfficiencyPoint",
    "FactoryModel",
    "FactoryRef",
    "FailureSpec",
    "FakePerformanceModel",
    "HfModelId",
    "HostAccelerator",
    "HostProfile",
    "HuggingFaceModel",
    "KnobRole",
    "LinkSpec",
    "MemoryReport",
    "ModelSpec",
    "NetworkTier",
    "NodeSpec",
    "OpKind",
    "ParallelPlan",
    "PeakCompute",
    "PerformanceModel",
    "Placement",
    "Precision",
    "Preset",
    "Recompute",
    "RunEstimate",
    "RunRecord",
    "ScalingKnob",
    "SoftwareVersions",
    "StageMemory",
    "StepCost",
    "StorageSpec",
    "check_performance_model",
    "check_round_trip",
    "fixtures",
]
