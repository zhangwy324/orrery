"""The preset resolver: what it completes, what it calls infeasible, and what it refuses."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from orrery.catalog import Catalog
from orrery.common import (
    Calibration,
    ClusterSpec,
    FakeLab,
    FakeResolver,
    Fidelity,
    Hyperparameters,
    Infeasible,
    LabDir,
    ModelSpec,
    NetworkTier,
    Origin,
    ParallelPlan,
    Placement,
    Preset,
    Provenance,
    ResolvedTrainingJob,
    RunEstimate,
    RunId,
    TrainingJobRequest,
    TrainingProxyRequest,
    TrainingTargetRequest,
    Unit,
    Value,
    check_resolver,
    check_round_trip,
    fixtures,
    load_config,
)
from orrery.lab import PresetResolver
from orrery.perf import FakePerformanceModel

PRESET = "large-dense-multi-rack"
RUN = fixtures.RESOLVER_RUN_ID


def _days(days: float) -> Value:
    return Value(magnitude=days * 24, unit=Unit.H, provenance=Provenance.ASSUMED)


def _request(
    nodes: int | None = None,
    per_node: int | None = None,
    time_limit: Value | None = None,
    fidelity: Fidelity | None = None,
) -> TrainingJobRequest:
    return TrainingJobRequest(
        target=TrainingTargetRequest(
            preset=PRESET, nodes=nodes, accelerators_per_node=per_node, time_limit=time_limit
        ),
        fidelity=fidelity,
    )


def _resolved(resolver: PresetResolver, request: TrainingJobRequest) -> ResolvedTrainingJob:
    result = resolver.resolve(request, RUN)
    assert isinstance(result, ResolvedTrainingJob), result
    return result


def _split(job: ResolvedTrainingJob) -> tuple[int, int]:
    return job.resources.nodes, job.resources.accelerators_per_node


class _CatalogOf(Catalog):
    """The catalogue, with ``preset`` in place of its own entry of that name."""

    def __init__(self, preset: Preset) -> None:
        super().__init__()
        self._only = preset

    def preset(self, name: str) -> Preset:
        assert name == self._only.name
        return self._only


def _preset_with(**changes: object) -> Preset:
    preset = fixtures.large_dense_preset()
    return preset.model_validate({**dict(preset), **changes})


def _cluster_of(nodes: int) -> ClusterSpec:
    """The preset's cluster grown to ``nodes`` nodes, so its plan fits in more than one way."""
    cluster = fixtures.multi_rack_cluster()
    link = cluster.tiers[0].link
    tiers = (NetworkTier(name="all", group_size=nodes, link=link),)
    return cluster.model_validate({**dict(cluster), "node_count": nodes, "tiers": tiers})


def _on_nodes(nodes: int) -> PresetResolver:
    return PresetResolver(catalog=_CatalogOf(_preset_with(cluster=_cluster_of(nodes))))


# What it completes


def test_resolver_passes_conformance() -> None:
    check_resolver(PresetResolver())


def test_preset_alone_resolves_as_the_fixture_does() -> None:
    result = PresetResolver().resolve(fixtures.preset_training_request(), RUN)

    assert result == fixtures.preset_training_resolution()


def test_preset_request_file_resolves(tmp_path: Path) -> None:
    path = tmp_path / "request.yaml"
    path.write_text(f"target:\n  preset: {PRESET}\n", encoding="utf-8")

    result = PresetResolver().resolve(load_config(path, TrainingJobRequest), RUN)

    assert result == fixtures.preset_training_resolution()


@pytest.mark.parametrize("time_limit", [None, _days(1400), _days(1)])
@pytest.mark.parametrize("per_node", [None, 8])
@pytest.mark.parametrize("nodes", [None, 16])
@pytest.mark.parametrize("fidelity", [None, Fidelity.MODELED])
def test_resources_set_in_the_request_are_kept_and_marked_user(
    nodes: int | None, per_node: int | None, time_limit: Value | None, fidelity: Fidelity | None
) -> None:
    request = _request(nodes, per_node, time_limit, fidelity)
    plain = _resolved(PresetResolver(), _request(fidelity=fidelity))

    job = _resolved(PresetResolver(), request)

    check_round_trip(job)
    assert job.request == request
    assert _split(job) == (16, 8)
    assert job.resources.time_limit == time_limit
    marks = {
        "resources.nodes": Origin.USER if nodes else Origin.DERIVED,
        "resources.accelerators_per_node": Origin.USER if per_node else Origin.DERIVED,
        "resources.time_limit": Origin.USER if time_limit else Origin.DEFAULT,
    }
    assert dict(job.origins) == {**plain.origins, **marks}
    # Everything else is as if none had been set.
    same = {"request": plain.request, "resources": plain.resources, "origins": plain.origins}
    assert job.model_validate({**dict(job), **same}) == plain


def test_modeled_preset_has_no_proxy() -> None:
    job = _resolved(PresetResolver(), _request(nodes=16, fidelity=Fidelity.MODELED))

    assert job.fidelity is Fidelity.MODELED
    assert job.proxy is None


@pytest.mark.parametrize(
    ("nodes", "per_node", "expected"),
    [
        (None, None, (16, 8)),
        (32, None, (32, 4)),
        (None, 2, (64, 2)),
        (None, 1, (128, 1)),
        (32, 4, (32, 4)),
        (16, 8, (16, 8)),
    ],
)
def test_plan_is_split_over_the_nodes_asked_for(
    nodes: int | None, per_node: int | None, expected: tuple[int, int]
) -> None:
    assert _split(_resolved(_on_nodes(128), _request(nodes, per_node))) == expected


def test_lab_runs_the_resolver_and_submits_its_job(tmp_path: Path) -> None:
    lab = FakeLab(fixtures.multi_rack_cluster(), LabDir(tmp_path), resolver=PresetResolver())
    resolved = lab.resolve(_request(nodes=16, fidelity=Fidelity.MODELED))
    assert not isinstance(resolved, Infeasible)

    job_id = lab.submit(lab.confirm(resolved, accept_defaults=True))

    assert [job.job_id for job in lab.queue()] == [job_id]


# Where the target comes from


def test_target_values_are_the_catalogues() -> None:
    model = fixtures.large_dense_model()
    text = model.model_dump_json()
    other = text.replace('"rope_theta":500000.0', '"rope_theta":1234.0')
    assert other != text
    plan = fixtures.large_dense_preset().plan
    tokens = fixtures.large_dense_preset().training_tokens
    preset = _preset_with(
        model=model.model_validate_json(other),
        cluster=_cluster_of(20),
        plan=plan.model_validate({**dict(plan), "global_batch_size": 1024}),
        training_tokens=tokens.model_validate({**dict(tokens), "magnitude": 3e12}),
    )

    job = _resolved(PresetResolver(catalog=_CatalogOf(preset)), _request())

    for field in ("model", "cluster", "plan", "training_tokens"):
        assert getattr(job.target, field) == getattr(preset, field)
        assert getattr(job.target, field) != getattr(fixtures.large_dense_preset(), field)
        assert job.origin("target", field) is Origin.PRESET


class _RecordingModel(FakePerformanceModel):
    """The performance model, keeping what each run was priced on."""

    def __init__(self) -> None:
        self.runs: list[tuple[Placement, Calibration, Value]] = []

    def training_run(
        self,
        model: ModelSpec,
        plan: ParallelPlan,
        cluster: ClusterSpec,
        placement: Placement,
        calibration: Calibration,
        tokens: Value,
    ) -> RunEstimate:
        self.runs.append((placement, calibration, tokens))
        return super().training_run(model, plan, cluster, placement, calibration, tokens)


def test_target_is_priced_by_the_performance_model_on_the_resolved_nodes() -> None:
    cluster = _cluster_of(64)
    accelerator = cluster.node.accelerator
    # Twice the memory, so the memory report differs from the stand-in's too.
    memory = accelerator.memory.model_validate(
        {**dict(accelerator.memory), "magnitude": 2 * accelerator.memory.magnitude}
    )
    accelerator = accelerator.model_validate({**dict(accelerator), "memory": memory})
    node = cluster.node.model_validate({**dict(cluster.node), "accelerator": accelerator})
    cluster = cluster.model_validate({**dict(cluster), "node": node})
    tokens = fixtures.large_dense_preset().training_tokens
    tokens = tokens.model_validate({**dict(tokens), "magnitude": 3e12})
    preset = _preset_with(cluster=cluster, training_tokens=tokens)
    performance = _RecordingModel()
    resolver = PresetResolver(catalog=_CatalogOf(preset), performance=performance)

    estimate = _resolved(resolver, _request(nodes=32)).target_estimate

    placement = cluster.placement(tuple(range(32)), 4)
    calibration = Catalog().calibration("H100-SXM5")
    assert performance.runs == [(placement, calibration, tokens)]
    model = FakePerformanceModel()
    assert estimate.run == model.training_run(
        preset.model, preset.plan, cluster, placement, calibration, tokens
    )
    assert estimate.memory == model.memory(preset.model, preset.plan, cluster)
    stand_in = fixtures.preset_training_resolution().target_estimate
    assert estimate.run != stand_in.run
    assert estimate.memory != stand_in.memory


# What it calls infeasible

_PLAN = f"the plan of preset '{PRESET}' uses exactly 128 accelerators"


@pytest.mark.parametrize("time_limit", [None, _days(2)])
@pytest.mark.parametrize("fidelity", [None, Fidelity.MODELED])
@pytest.mark.parametrize(
    ("cluster_nodes", "asked", "nearest", "reason"),
    [
        pytest.param(
            16,
            (17, None),
            (16, None),
            "the request asks for 17 nodes, but cluster 'multi-rack' has 16",
            id="more-nodes-than-the-cluster",
        ),
        pytest.param(
            16,
            (32, 4),
            (16, 8),
            "the request asks for 32 nodes, but cluster 'multi-rack' has 16",
            id="split-over-more-nodes-than-the-cluster",
        ),
        pytest.param(
            16,
            (None, 9),
            (None, 8),
            "the request asks for 9 accelerators per node, but the nodes of cluster "
            "'multi-rack' have 8",
            id="more-per-node-than-a-node-has",
        ),
        pytest.param(
            16,
            (8, 16),
            (16, 8),
            "the request asks for 16 accelerators per node, but the nodes of cluster "
            "'multi-rack' have 8",
            id="split-over-larger-nodes-than-the-clusters",
        ),
        pytest.param(
            16,
            (8, None),
            (16, None),
            f"{_PLAN}, which on 8 nodes take 16 each, but the nodes of cluster 'multi-rack' have 8",
            id="too-few-nodes",
        ),
        pytest.param(
            16,
            (1, None),
            (16, None),
            f"{_PLAN}, which on 1 node take 128 each, but the nodes of cluster 'multi-rack' have 8",
            id="one-node",
        ),
        pytest.param(
            16,
            (1, 8),
            (16, 8),
            f"{_PLAN}, but 1 node with 8 on each make 8",
            id="one-node-full",
        ),
        pytest.param(
            16,
            (None, 4),
            (None, 8),
            f"{_PLAN}, which at 4 per node take 32 nodes, but cluster 'multi-rack' has 16",
            id="too-few-per-node",
        ),
        pytest.param(
            16,
            (None, 3),
            (None, 8),
            f"{_PLAN}, which do not fill whole nodes at 3 on each",
            id="per-node-does-not-divide-the-plan",
        ),
        pytest.param(
            16,
            (16, 4),
            (16, 8),
            f"{_PLAN}, but 16 nodes with 4 on each make 64",
            id="product-too-small",
        ),
        pytest.param(
            64,
            (32, 8),
            (32, 4),
            f"{_PLAN}, but 32 nodes with 8 on each make 256",
            id="nearest-keeps-the-nodes",
        ),
        pytest.param(
            64,
            (17, 4),
            (32, 4),
            f"{_PLAN}, but 17 nodes with 4 on each make 68",
            id="nearest-keeps-the-accelerators-per-node",
        ),
        pytest.param(
            64,
            (60, None),
            (64, None),
            f"{_PLAN}, which cannot be shared equally by 60 nodes",
            id="nearest-in-nodes",
        ),
        pytest.param(
            64,
            (24, None),
            (16, None),
            f"{_PLAN}, which cannot be shared equally by 24 nodes",
            id="tie-goes-to-fewer-nodes",
        ),
        pytest.param(
            64,
            (None, 5),
            (None, 4),
            f"{_PLAN}, which do not fill whole nodes at 5 on each",
            id="nearest-in-accelerators-per-node",
        ),
        pytest.param(
            64,
            (30, 3),
            (32, 4),
            f"{_PLAN}, but 30 nodes with 3 on each make 90",
            id="nearest-in-both",
        ),
    ],
)
def test_split_that_does_not_fit_is_infeasible_with_a_nearest_request_that_resolves(
    cluster_nodes: int,
    asked: tuple[int | None, int | None],
    nearest: tuple[int | None, int | None],
    reason: str,
    time_limit: Value | None,
    fidelity: Fidelity | None,
) -> None:
    resolver = PresetResolver() if cluster_nodes == 16 else _on_nodes(cluster_nodes)
    request = _request(*asked, time_limit, fidelity)

    result = resolver.resolve(request, RUN)

    assert isinstance(result, Infeasible)
    assert result == Infeasible(
        request=request, reason=reason, nearest=_request(*nearest, time_limit, fidelity)
    )
    check_round_trip(result)
    assert isinstance(resolver.resolve(result.nearest, RUN), ResolvedTrainingJob)


def test_preset_that_cannot_fill_whole_nodes_of_its_cluster_is_refused() -> None:
    plan = ParallelPlan(
        data_parallel_size=127, micro_batch_size=1, global_batch_size=127, seq_length=8192
    )
    resolver = PresetResolver(catalog=_CatalogOf(_preset_with(plan=plan)))

    with pytest.raises(ValueError) as error:
        resolver.resolve(_request(nodes=16), RUN)

    assert str(error.value) == (
        f"preset '{PRESET}' cannot run on its own cluster: its plan's 127 accelerators do not "
        "fill whole nodes equally"
    )


# What it refuses


def test_unknown_preset_is_refused_naming_the_known_ones() -> None:
    request = TrainingJobRequest(target=TrainingTargetRequest(preset="llama-9"), seed=3)

    with pytest.raises(ValueError) as error:
        PresetResolver().resolve(request, RUN)

    assert str(error.value) == f"the catalogue has no preset 'llama-9'; it has: '{PRESET}'"


@pytest.mark.parametrize(
    ("request_", "named"),
    [
        (
            TrainingJobRequest(
                target=TrainingTargetRequest(
                    preset=PRESET,
                    model=fixtures.large_dense_model(),
                    tokens_per_parameter=20,
                    nodes=3,
                )
            ),
            "target.model, target.tokens_per_parameter",
        ),
        (
            TrainingJobRequest(
                target=TrainingTargetRequest(preset=PRESET),
                proxy=TrainingProxyRequest(
                    time_budget=_days(1), hyperparameters=Hyperparameters(learning_rate=0.1)
                ),
                fidelity=Fidelity.REAL,
                seed=0,
            ),
            "proxy.time_budget, proxy.hyperparameters, fidelity, seed",
        ),
    ],
)
def test_preset_request_setting_what_is_not_supported_is_refused_naming_it(
    request_: TrainingJobRequest, named: str
) -> None:
    with pytest.raises(ValueError) as error:
        PresetResolver().resolve(request_, RUN)

    assert str(error.value) == (
        f"Orrery cannot change {named} of a preset yet; leave out what is named here. Beside "
        "target.preset, a request may set target.nodes, target.accelerators_per_node, "
        "target.time_limit and fidelity: modeled"
    )


@pytest.mark.parametrize(
    "request_", [TrainingJobRequest(), TrainingJobRequest(target=TrainingTargetRequest(nodes=16))]
)
def test_request_without_a_preset_that_nothing_knows_is_refused_saying_what_works(
    request_: TrainingJobRequest,
) -> None:
    with pytest.raises(ValueError) as error:
        PresetResolver().resolve(request_, RUN)

    assert str(error.value) == (
        "Orrery cannot complete this request yet; for now, ask for a training job by its "
        f"preset: set target.preset to '{PRESET}'"
    )


def test_eval_under_its_checkpoints_run_id_is_refused_for_that_reason() -> None:
    request = fixtures.eval_request()
    run_id: RunId = request.checkpoint.run_id

    with pytest.raises(ValidationError) as expected:
        FakeResolver().resolve(request, run_id)
    with pytest.raises(ValidationError) as error:
        PresetResolver().resolve(request, run_id)

    assert str(error.value) == str(expected.value)
