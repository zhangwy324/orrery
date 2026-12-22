"""A first resolver: it completes a request that names a preset, for the nodes asked for.

The target side is real: its values come from the catalogue and its price from the
performance model. The proxy side, and every request that names no preset, still comes from
the shared stand-in, which knows a few fixed requests. So a preset request may set what its
job asks the scheduler for, or ask for a Modeled job, and nothing else yet.
"""

from pydantic import ValidationError

from orrery.catalog import Catalog
from orrery.common import (
    ClusterSpec,
    Contract,
    Estimate,
    FakeResolver,
    Fidelity,
    FrozenMap,
    Infeasible,
    JobRequest,
    Origin,
    ParallelPlan,
    PerformanceModel,
    Preset,
    ResolvedJob,
    ResolvedTrainingJob,
    Resources,
    RunId,
    TrainingJobRequest,
    TrainingTarget,
    fixtures,
)
from orrery.perf import FakePerformanceModel

_RESOURCE_FIELDS = ("nodes", "accelerators_per_node", "time_limit")
"""The target fields a request may set beside its preset."""


class PresetResolver:
    """A ``Resolver`` for requests that name a catalogue preset.

    Such a request may also set ``nodes``, ``accelerators_per_node`` and ``time_limit`` on
    its target, and ``fidelity: modeled``. Nodes and accelerators per node left out are
    derived, on as few nodes as possible. If those set cannot hold the preset's plan exactly
    on its cluster, the answer is an ``Infeasible`` whose nearest request changes only the
    numbers that are in the way.

    ``resolve`` raises ``ValueError``, with a message meant for the user, for a preset the
    catalogue lacks and for a request it cannot complete yet.
    """

    def __init__(
        self, *, catalog: Catalog | None = None, performance: PerformanceModel | None = None
    ) -> None:
        self._catalog = catalog or Catalog()
        self._performance = performance or FakePerformanceModel()
        self._stand_in = FakeResolver()

    def resolve(self, request: JobRequest, run_id: RunId) -> ResolvedJob | Infeasible:
        if not isinstance(request, TrainingJobRequest) or request.target.preset is None:
            return self._ask_stand_in(request, run_id)
        preset = self._catalog.preset(request.target.preset)
        _refuse_unsupported(request)
        # The stand-in knows the request without its resources, so they are put back below.
        answer = self._ask_stand_in(_with_target(request, dict.fromkeys(_RESOURCE_FIELDS)), run_id)
        assert isinstance(answer, ResolvedTrainingJob)
        splits = _splits(preset.plan, preset.cluster)
        if not splits:
            raise ValueError(
                f"preset {preset.name!r} cannot run on its own cluster: its plan's "
                f"{preset.plan.world_size} accelerators do not fill whole nodes equally"
            )
        asked = request.target
        fitting = [s for s in splits if _changes(asked.nodes, asked.accelerators_per_node, s) == 0]
        if not fitting:
            return _infeasible(request, preset, splits)
        nodes, per_node = fitting[0]
        return ResolvedTrainingJob(
            request=request,
            target=TrainingTarget(
                model=preset.model,
                cluster=preset.cluster,
                plan=preset.plan,
                training_tokens=preset.training_tokens,
            ),
            proxy=answer.proxy,
            fidelity=answer.fidelity,
            resources=Resources(
                nodes=nodes, accelerators_per_node=per_node, time_limit=asked.time_limit
            ),
            time_budget=answer.time_budget,
            origins=FrozenMap(
                {
                    **answer.origins,
                    **{
                        f"resources.{field}": Origin.USER
                        for field in _RESOURCE_FIELDS
                        if getattr(asked, field) is not None
                    },
                }
            ),
            proxy_plan=answer.proxy_plan,
            conflicts=answer.conflicts,
            target_estimate=self._price(preset, nodes, per_node, answer.target_estimate),
            proxy_estimate=answer.proxy_estimate,
        )

    def _ask_stand_in(self, request: JobRequest, run_id: RunId) -> ResolvedJob | Infeasible:
        try:
            return self._stand_in.resolve(request, run_id)
        except ValidationError:  # a known request, given a run ID it cannot have
            raise
        except ValueError as error:
            known = fixtures.preset_training_request().target.preset
            raise ValueError(
                "Orrery cannot complete this request yet; for now, ask for a training job by "
                f"its preset: set target.preset to {known!r}"
            ) from error

    def _price(self, preset: Preset, nodes: int, per_node: int, stand_in: Estimate) -> Estimate:
        """The performance model's estimate of ``preset`` on the cluster's first ``nodes``.

        The model has no call for a parameter count, so that one is the stand-in's.
        """
        cluster = preset.cluster
        return Estimate(
            parameters=stand_in.parameters,
            run=self._performance.training_run(
                preset.model,
                preset.plan,
                cluster,
                cluster.placement(tuple(range(nodes)), per_node),
                self._catalog.calibration(cluster.node.accelerator.name),
                preset.training_tokens,
            ),
            memory=self._performance.memory(preset.model, preset.plan, cluster),
        )


def _with_target(request: TrainingJobRequest, changes: dict[str, int | None]) -> TrainingJobRequest:
    target = request.target.model_validate({**dict(request.target), **changes})
    return request.model_validate({**dict(request), "target": target})


def _refuse_unsupported(request: TrainingJobRequest) -> None:
    """Raise ``ValueError``, naming them, if the request sets values it cannot use yet."""
    extra = _set_fields("target.", request.target, but=("preset", *_RESOURCE_FIELDS))
    extra += _set_fields("proxy.", request.proxy)
    if request.fidelity not in (None, Fidelity.MODELED):
        extra.append("fidelity")
    if request.seed is not None:
        extra.append("seed")
    if extra:
        raise ValueError(
            f"Orrery cannot change {', '.join(extra)} of a preset yet; leave out what is named "
            "here. Beside target.preset, a request may set target.nodes, "
            "target.accelerators_per_node, target.time_limit and fidelity: modeled"
        )


def _set_fields(prefix: str, side: Contract, but: tuple[str, ...] = ()) -> list[str]:
    return [prefix + name for name, value in side if name not in but and value is not None]


type _Split = tuple[int, int]
"""Nodes, and accelerators on each."""


def _splits(plan: ParallelPlan, cluster: ClusterSpec) -> list[_Split]:
    """Every way to hold exactly the plan's accelerators on the cluster, fewest nodes first."""
    world = plan.world_size
    return [
        (world // per_node, per_node)
        for per_node in range(cluster.node.accelerators_per_node, 0, -1)
        if world % per_node == 0 and world // per_node <= cluster.node_count
    ]


def _changes(nodes: int | None, per_node: int | None, split: _Split) -> int:
    """How many of the numbers asked for ``split`` does not keep."""
    return (nodes not in (None, split[0])) + (per_node not in (None, split[1]))


def _infeasible(request: TrainingJobRequest, preset: Preset, splits: list[_Split]) -> Infeasible:
    """Why no split is the one asked for, and the request for the nearest: the one that keeps
    more of the numbers asked for, then the closest in nodes, then in accelerators per node."""
    nodes, per_node = request.target.nodes, request.target.accelerators_per_node

    def distance(split: _Split) -> tuple[int, int, int]:
        return (
            _changes(nodes, per_node, split),
            0 if nodes is None else abs(split[0] - nodes),
            0 if per_node is None else abs(split[1] - per_node),
        )

    nearest = min(splits, key=distance)
    return Infeasible(
        request=request,
        reason=_reason(nodes, per_node, preset),
        nearest=_with_target(
            request,
            {
                "nodes": None if nodes is None else nearest[0],
                "accelerators_per_node": None if per_node is None else nearest[1],
            },
        ),
    )


def _reason(nodes: int | None, per_node: int | None, preset: Preset) -> str:
    cluster, world = preset.cluster, preset.plan.world_size
    most = cluster.node.accelerators_per_node
    too_many_nodes = f"but cluster {cluster.name!r} has {cluster.node_count}"
    too_many_per_node = f"but the nodes of cluster {cluster.name!r} have {most}"
    if nodes is not None and nodes > cluster.node_count:
        return f"the request asks for {nodes} nodes, {too_many_nodes}"
    if per_node is not None and per_node > most:
        return f"the request asks for {per_node} accelerators per node, {too_many_per_node}"
    uses = f"the plan of preset {preset.name!r} uses exactly {world} accelerators"
    if nodes is None:
        assert per_node is not None
        if world % per_node:
            return f"{uses}, which do not fill whole nodes at {per_node} on each"
        needed = f"{world // per_node} nodes"
        return f"{uses}, which at {per_node} per node take {needed}, {too_many_nodes}"
    on = "1 node" if nodes == 1 else f"{nodes} nodes"
    if per_node is not None:
        return f"{uses}, but {on} with {per_node} on each make {nodes * per_node}"
    if world % nodes:
        return f"{uses}, which cannot be shared equally by {on}"
    return f"{uses}, which on {on} take {world // nodes} each, {too_many_per_node}"
