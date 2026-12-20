"""The fleet: accelerators, nodes, links, storage and failure rates, and where a job lands."""

import itertools
import math
from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from orrery.common.contracts.workload import Precision
from orrery.common.core import Contract, Dimension, NonBlank, Value


def check_measure(value: Value, dimension: Dimension, what: str) -> None:
    if value.unit.dimension is not dimension:
        raise ValueError(f"{what} must measure {dimension}, not {value.unit.value!r}")
    if value.magnitude <= 0:
        raise ValueError(f"{what} must be positive")


class PeakCompute(Contract):
    """An accelerator's dense (not sparse) peak throughput at one precision (PRD §6.2).

    An integer precision's rate is integer operations per second (``TOP/s``); a
    floating-point one's is FLOP per second.
    """

    precision: Precision
    rate: Value

    @model_validator(mode="after")
    def _a_rate(self) -> Self:
        integer = self.precision is Precision.INT8
        dimension = Dimension.OP_RATE if integer else Dimension.COMPUTE_RATE
        check_measure(self.rate, dimension, f"{self.precision} peak compute")
        return self


def check_unique_precisions(peaks: tuple[PeakCompute, ...]) -> None:
    precisions = [peak.precision for peak in peaks]
    if len(set(precisions)) != len(precisions):
        raise ValueError("a precision appears more than once in peak compute")


class AcceleratorSpec(Contract):
    """One accelerator model, as its datasheet gives it: memory, bandwidth, peak compute."""

    name: NonBlank
    memory: Value
    memory_bandwidth: Value
    peak_compute: tuple[PeakCompute, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_measure(self.memory, Dimension.DATA, "memory")
        check_measure(self.memory_bandwidth, Dimension.DATA_RATE, "memory bandwidth")
        check_unique_precisions(self.peak_compute)
        return self

    def peak(self, precision: Precision) -> Value | None:
        """The dense peak at ``precision``, or None if the accelerator lacks it."""
        return next((p.rate for p in self.peak_compute if p.precision is precision), None)


class LinkSpec(Contract):
    """A network link: bandwidth per accelerator in each direction, and latency.

    Within a node that is each accelerator's share of the node's fabric; above it, each
    accelerator's port, so a node injects ``accelerators_per_node`` times ``bandwidth``.
    """

    name: NonBlank
    bandwidth: Value
    latency: Value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_measure(self.bandwidth, Dimension.DATA_RATE, "link bandwidth")
        check_measure(self.latency, Dimension.TIME, "link latency")
        return self


class NodeSpec(Contract):
    """One kind of server: its accelerators, the link between them, and host memory."""

    name: NonBlank
    accelerator: AcceleratorSpec
    accelerators_per_node: int = Field(ge=1)
    intra_node_link: LinkSpec | None = None
    host_memory: Value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_measure(self.host_memory, Dimension.DATA, "host memory")
        if self.accelerators_per_node > 1 and self.intra_node_link is None:
            raise ValueError("a node with several accelerators needs an intra-node link")
        return self


class NetworkTier(Contract):
    """One level of the network above the node (T8-D5).

    The first tier joins ``group_size`` nodes (a rack, say); each later tier joins
    ``group_size`` groups of the tier below. ``oversubscription`` is the taper at this
    tier's entry: the bandwidth the groups below offer it, over the bandwidth it carries
    between them (1 is non-blocking, 2 halves traffic that crosses this tier).
    """

    name: NonBlank
    group_size: int = Field(ge=2)
    link: LinkSpec
    oversubscription: float = Field(default=1.0, ge=1.0, allow_inf_nan=False)


class StorageSpec(Contract):
    """The shared filesystem or object store: capacity and aggregate bandwidth."""

    name: NonBlank
    capacity: Value
    read_bandwidth: Value
    write_bandwidth: Value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_measure(self.capacity, Dimension.DATA, "storage capacity")
        check_measure(self.read_bandwidth, Dimension.DATA_RATE, "storage read bandwidth")
        check_measure(self.write_bandwidth, Dimension.DATA_RATE, "storage write bandwidth")
        return self


class Component(StrEnum):
    """A part of the fleet that fails on its own (PRD §5.2)."""

    ACCELERATOR = "accelerator"
    NODE = "node"
    LINK = "link"


class ComponentReliability(Contract):
    """One component's mean time between failures, for each unit of it."""

    component: Component
    mtbf: Value

    @model_validator(mode="after")
    def _a_time(self) -> Self:
        check_measure(self.mtbf, Dimension.TIME, "MTBF")
        return self


class FailureSpec(Contract):
    """How often each part of the fleet fails; the fleet rate scales with its size."""

    components: tuple[ComponentReliability, ...] = ()

    @model_validator(mode="after")
    def _unique(self) -> Self:
        names = [c.component for c in self.components]
        if len(set(names)) != len(names):
            raise ValueError("a component appears more than once")
        return self


class ClusterSpec(Contract):
    """A cluster of identical nodes (T8-D6) on a tiered network, with storage and failures.

    Nodes are numbered from 0, filling the first tier's groups in order. The tiers must
    hold every node, and each must be needed: the product of the group sizes is at least
    ``node_count``, and without the top tier it is less. Tier names are distinct.
    """

    name: NonBlank
    node: NodeSpec
    node_count: int = Field(ge=1)
    tiers: tuple[NetworkTier, ...] = ()
    storage: StorageSpec
    failures: FailureSpec = FailureSpec()

    @model_validator(mode="after")
    def _tiers_hold_the_nodes(self) -> Self:
        names = [tier.name for tier in self.tiers]
        if len(set(names)) != len(names):
            raise ValueError("a network tier name appears more than once")
        below_top = math.prod(tier.group_size for tier in self.tiers[:-1])
        capacity = below_top * (self.tiers[-1].group_size if self.tiers else 1)
        if capacity < self.node_count:
            raise ValueError(
                f"the network tiers hold {capacity} nodes, fewer than {self.node_count}"
            )
        if self.tiers and below_top >= self.node_count:
            raise ValueError(
                f"the tiers below {self.tiers[-1].name!r} already hold the cluster's "
                f"{self.node_count} nodes"
            )
        return self

    @property
    def accelerator_count(self) -> int:
        return self.node_count * self.node.accelerators_per_node

    def placement(self, nodes: tuple[int, ...], accelerators_per_node: int) -> "Placement":
        """A placement on this cluster. Raises ``ValueError`` if it does not fit."""
        placement = Placement(
            cluster=self.name, nodes=nodes, accelerators_per_node=accelerators_per_node
        )
        self.check(placement)
        return placement

    def check(self, placement: "Placement") -> None:
        """Raise ``ValueError`` unless ``placement`` fits this cluster."""
        if placement.cluster != self.name:
            raise ValueError(f"placement is on {placement.cluster!r}, not {self.name!r}")
        if placement.nodes[-1] >= self.node_count:
            raise ValueError(f"node {placement.nodes[-1]} is outside {self.node_count} nodes")
        if placement.accelerators_per_node > self.node.accelerators_per_node:
            raise ValueError(
                f"{placement.accelerators_per_node} accelerators per node, "
                f"but nodes have {self.node.accelerators_per_node}"
            )


class Placement(Contract):
    """Which nodes of a cluster an allocation uses, and how many accelerators on each.

    Node numbers are sorted and distinct; racks and links follow from the cluster's tiers.
    """

    cluster: NonBlank
    nodes: tuple[int, ...] = Field(min_length=1)
    accelerators_per_node: int = Field(ge=1)

    @model_validator(mode="after")
    def _sorted_distinct(self) -> Self:
        if self.nodes[0] < 0 or any(a >= b for a, b in itertools.pairwise(self.nodes)):
            raise ValueError("nodes must be distinct, sorted and non-negative")
        return self

    @property
    def accelerator_count(self) -> int:
        return len(self.nodes) * self.accelerators_per_node
