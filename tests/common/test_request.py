import re
from collections.abc import Callable
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from orrery.common import (
    DEFAULT_TOKENS_PER_PARAMETER,
    CheckpointRef,
    ClusterSpec,
    Conflict,
    Estimate,
    EvalJob,
    EvalJobRequest,
    FakePerformanceModel,
    FakeResolver,
    Fidelity,
    FrozenMap,
    HfModelId,
    Infeasible,
    JobRequest,
    ModelSpec,
    Origin,
    ParallelPlan,
    Provenance,
    ProxyRule,
    ResolvedEvalJob,
    ResolvedJob,
    ResolvedServingJob,
    ResolvedTrainingJob,
    Resolver,
    Resources,
    RuleApplication,
    RunEstimate,
    RunId,
    RunRecord,
    ServingJob,
    ServingJobRequest,
    ServingLayout,
    TrainingJob,
    TrainingJobRequest,
    TrainingProxyRequest,
    TrainingTarget,
    TrainingTargetRequest,
    Unit,
    Value,
    check_resolver,
    check_round_trip,
    fixtures,
)


def _tokens(count: float) -> Value:
    return Value(magnitude=count, unit=Unit.TOKENS, provenance=Provenance.ASSUMED)


def _hours(hours: float) -> Value:
    return Value(magnitude=hours, unit=Unit.H, provenance=Provenance.ASSUMED)


def _rebuilt(resolved: ResolvedTrainingJob, **changes: Any) -> ResolvedTrainingJob:
    return ResolvedTrainingJob.model_validate({**dict(resolved), **changes})


def _marks(resolved: ResolvedTrainingJob, **changes: Origin | None) -> FrozenMap[Origin]:
    """``resolved``'s marks with the paths in ``changes`` (``__`` for ``.``) changed or dropped."""
    origins = dict(resolved.origins)
    for key, origin in changes.items():
        path = key.replace("__", ".")
        if origin is None:
            del origins[path]
        else:
            origins[path] = origin
    return FrozenMap(origins)


def _proxy_of(resolved: ResolvedTrainingJob) -> TrainingJob:
    assert resolved.proxy is not None
    return resolved.proxy


# Requests


def test_every_request_fixture_and_its_resolution_round_trip() -> None:
    for request, result in fixtures.resolutions():
        check_round_trip(request)
        check_round_trip(result)


def test_the_short_fixtures_train_the_tokens_their_requests_set() -> None:
    short = fixtures.short_training_resolution()
    host = fixtures.short_host_training_resolution()
    for resolved in (short, host):
        proxy = _proxy_of(resolved)
        tokens = resolved.request.proxy.training_tokens
        assert tokens is not None and proxy.steps * proxy.plan.tokens_per_step == tokens.magnitude
        assert proxy.steps == 128
        assert resolved.origin("proxy", "steps") is Origin.USER
        assert ProxyRule.TOKENS_PER_PARAMETER not in {r.rule for r in resolved.proxy_plan}
        assert resolved.conflicts == ()
    # The same target as the full-length fixtures: a cluster job, and one on the host's node.
    assert short.target == fixtures.proxied_training_resolution().target
    assert host.resources == fixtures.host_budget_training_resolution().resources
    for untargeted in (host, fixtures.host_budget_training_resolution()):
        assert ProxyRule.SAME_AS_TARGET in {r.rule for r in untargeted.proxy_plan}


def test_an_empty_request_sets_nothing_on_either_side() -> None:
    request = TrainingJobRequest()
    assert request.target == TrainingTargetRequest()
    assert request.proxy.is_empty
    assert (request.fidelity, request.seed) == (None, None)


def test_a_request_round_trips_through_json_by_its_kind() -> None:
    request = fixtures.proxied_training_request()
    text = request.model_dump_json()
    assert '"kind":"training"' in text
    assert TrainingJobRequest.model_validate_json(text) == request


@pytest.mark.parametrize("side", [TrainingTargetRequest, TrainingProxyRequest])
def test_a_request_side_refuses_tokens_given_both_ways(side: type[Any]) -> None:
    with pytest.raises(ValidationError, match="not both"):
        side(training_tokens=_tokens(1e9), tokens_per_parameter=20.0)


@pytest.mark.parametrize("side", [TrainingTargetRequest, TrainingProxyRequest])
def test_a_request_side_refuses_tokens_that_are_not_a_positive_token_count(
    side: type[Any],
) -> None:
    with pytest.raises(ValidationError, match="tokens"):
        side(training_tokens=_hours(1))
    with pytest.raises(ValidationError, match="positive"):
        side(training_tokens=_tokens(0))


@pytest.mark.parametrize("ratio", [0.0, -1.0, float("inf"), "20"])
def test_a_request_refuses_a_tokens_per_parameter_ratio_that_is_not_a_positive_number(
    ratio: object,
) -> None:
    with pytest.raises(ValidationError, match="tokens_per_parameter"):
        TrainingProxyRequest.model_validate({"tokens_per_parameter": ratio})


def test_a_proxy_request_refuses_a_plan_for_more_than_one_device() -> None:
    plan = ParallelPlan(data_parallel_size=2, micro_batch_size=1, global_batch_size=2, seq_length=8)
    with pytest.raises(ValidationError, match="one device"):
        TrainingProxyRequest(plan=plan)


def test_a_proxy_request_refuses_a_time_budget_that_is_not_a_positive_time() -> None:
    with pytest.raises(ValidationError, match="time budget"):
        TrainingProxyRequest(time_budget=_tokens(5))
    with pytest.raises(ValidationError, match="positive"):
        TrainingProxyRequest(time_budget=_hours(0))


def test_a_target_request_refuses_a_time_limit_that_is_not_a_time() -> None:
    with pytest.raises(ValidationError, match="time limit"):
        TrainingTargetRequest(time_limit=_tokens(5))


def test_a_target_request_refuses_more_nodes_or_accelerators_than_its_cluster_has() -> None:
    cluster = fixtures.multi_rack_cluster()
    TrainingTargetRequest(cluster=cluster, nodes=16, accelerators_per_node=8)
    with pytest.raises(ValidationError, match="17 nodes"):
        TrainingTargetRequest(cluster=cluster, nodes=17)
    with pytest.raises(ValidationError, match="9 accelerators per node"):
        TrainingTargetRequest(cluster=cluster, accelerators_per_node=9)


def test_a_target_request_refuses_a_node_count_below_one() -> None:
    with pytest.raises(ValidationError, match="nodes"):
        TrainingTargetRequest(nodes=0)


def test_a_modeled_request_sets_nothing_on_the_proxy() -> None:
    TrainingJobRequest(fidelity=Fidelity.MODELED)
    with pytest.raises(ValidationError, match="no proxy"):
        TrainingJobRequest(
            fidelity=Fidelity.MODELED, proxy=TrainingProxyRequest(time_budget=_hours(1))
        )
    with pytest.raises(ValidationError, match="no proxy"):
        TrainingJobRequest(fidelity=Fidelity.MODELED, seed=3)


def test_a_request_refuses_a_seed_that_is_not_an_integer() -> None:
    with pytest.raises(ValidationError, match="seed"):
        TrainingJobRequest.model_validate_json('{"seed": "3"}')


# Resolved jobs


def test_a_resolved_job_marks_every_field_once() -> None:
    resolved = fixtures.proxied_training_resolution()
    assert tuple(resolved.origins) == resolved.marked_fields
    assert "proxy.run_id" not in resolved.origins
    assert "proxy.kind" not in resolved.origins
    assert {"time_budget", "fidelity", "resources.nodes"} <= set(resolved.origins)


def test_a_modeled_resolution_marks_no_proxy_field() -> None:
    resolved = fixtures.modeled_training_resolution()
    assert not any(p.startswith("proxy.") for p in resolved.origins)
    assert "time_budget" not in resolved.origins


def test_a_resolved_job_refuses_a_missing_mark() -> None:
    resolved = fixtures.proxied_training_resolution()
    with pytest.raises(ValidationError, match="marks missing"):
        _rebuilt(resolved, origins=_marks(resolved, proxy__seed=None))


def test_a_resolved_job_refuses_a_mark_for_no_field() -> None:
    resolved = fixtures.modeled_training_resolution()
    with pytest.raises(ValidationError, match="marks for no field"):
        _rebuilt(resolved, origins=_marks(resolved, proxy__seed=Origin.DEFAULT))


def test_a_resolved_job_refuses_a_derived_proxy_value_no_rule_sets() -> None:
    resolved = fixtures.proxied_training_resolution()
    with pytest.raises(ValidationError, match="no rule"):
        _rebuilt(resolved, origins=_marks(resolved, proxy__seed=Origin.DERIVED))


def test_a_resolved_job_refuses_a_rule_setting_a_field_that_is_not_derived() -> None:
    resolved = fixtures.proxied_training_resolution()
    extra = RuleApplication(rule=ProxyRule.SAME_AS_TARGET, fields=("proxy.seed",), note="n")
    with pytest.raises(ValidationError, match="not a derived field"):
        _rebuilt(resolved, proxy_plan=(*resolved.proxy_plan, extra))


def test_a_resolved_job_refuses_a_preset_mark_when_the_request_names_no_preset() -> None:
    resolved = fixtures.proxied_training_resolution()
    with pytest.raises(ValidationError, match="names no preset"):
        _rebuilt(resolved, origins=_marks(resolved, target__plan=Origin.PRESET))


def test_a_resolved_job_keeps_a_value_the_request_sets_and_marks_it_user() -> None:
    resolved = fixtures.proxied_training_resolution()
    assert resolved.origin("target", "model") is Origin.USER
    assert resolved.target.model == fixtures.large_dense_model()
    with pytest.raises(ValidationError, match=r"target\.model"):
        _rebuilt(resolved, origins=_marks(resolved, target__model=Origin.DERIVED))


def test_a_resolved_job_refuses_a_time_budget_other_than_the_requests() -> None:
    resolved = fixtures.proxied_training_resolution()
    with pytest.raises(ValidationError, match="time_budget"):
        _rebuilt(resolved, time_budget=_hours(11))


def test_a_resolved_job_refuses_a_seed_other_than_the_requests() -> None:
    resolved = fixtures.proxied_training_resolution()
    proxy = _proxy_of(resolved)
    request = TrainingJobRequest.model_validate({**dict(resolved.request), "seed": proxy.seed})
    seeded = _rebuilt(resolved, request=request, origins=_marks(resolved, proxy__seed=Origin.USER))
    other = TrainingJob.model_validate({**dict(proxy), "seed": proxy.seed + 1})
    with pytest.raises(ValidationError, match=r"proxy\.seed"):
        _rebuilt(seeded, proxy=other)


def test_a_real_job_has_a_proxy_and_a_modeled_one_has_none() -> None:
    real = fixtures.proxied_training_resolution()
    modeled = fixtures.modeled_training_resolution()
    with pytest.raises(ValidationError, match="only if, it is Modeled"):
        _rebuilt(real, fidelity=Fidelity.MODELED)
    with pytest.raises(ValidationError, match="only if, it is Modeled"):
        _rebuilt(modeled, fidelity=Fidelity.SAMPLED)


def test_a_resolved_job_gives_a_proxy_estimate_and_time_budget_with_a_proxy_only() -> None:
    real = fixtures.proxied_training_resolution()
    modeled = fixtures.modeled_training_resolution()
    with pytest.raises(ValidationError, match="proxy estimate"):
        _rebuilt(real, proxy_estimate=None)
    with pytest.raises(ValidationError, match="proxy estimate"):
        _rebuilt(modeled, proxy_estimate=real.proxy_estimate)
    with pytest.raises(ValidationError, match="time budget is given"):
        _rebuilt(modeled, time_budget=_hours(1))


def test_a_proxy_never_passes_its_time_budget() -> None:
    resolved = fixtures.conflicting_budget_training_resolution()
    estimate = resolved.proxy_estimate
    assert estimate is not None and resolved.time_budget is not None
    assert estimate.run.time.magnitude <= resolved.time_budget.to(Unit.S).magnitude
    request = TrainingJobRequest.model_validate(
        {
            **dict(resolved.request),
            "proxy": TrainingProxyRequest.model_validate(
                {**dict(resolved.request.proxy), "time_budget": _hours(0.1)}
            ),
        }
    )
    with pytest.raises(ValidationError, match="passes its time budget"):
        _rebuilt(resolved, request=request, time_budget=_hours(0.1))


def test_a_proxy_may_take_exactly_its_time_budget() -> None:
    resolved = fixtures.conflicting_budget_training_resolution()
    estimate = resolved.proxy_estimate
    assert estimate is not None
    budget = Value(
        magnitude=estimate.run.time.to(Unit.S).magnitude, unit=Unit.S, provenance=Provenance.ASSUMED
    )
    request = _with_proxy_request(resolved, time_budget=budget)
    assert _rebuilt(resolved, request=request, time_budget=budget).time_budget == budget


def test_a_proxy_estimate_runs_the_proxy_jobs_steps() -> None:
    resolved = fixtures.proxied_training_resolution()
    proxy = _proxy_of(resolved)
    fewer = TrainingJob.model_validate({**dict(proxy), "steps": proxy.steps - 1})
    with pytest.raises(ValidationError, match="steps"):
        _rebuilt(resolved, proxy=fewer)


def test_a_resolved_job_holds_exactly_the_accelerators_its_plan_uses() -> None:
    resolved = fixtures.proxied_training_resolution()
    with pytest.raises(ValidationError, match="holds 64 accelerators"):
        _rebuilt(
            resolved,
            resources=Resources(nodes=8, accelerators_per_node=8),
            request=TrainingJobRequest.model_validate(
                {
                    **dict(resolved.request),
                    "target": TrainingTargetRequest.model_validate(
                        {**dict(resolved.request.target), "nodes": 8}
                    ),
                }
            ),
        )
    assert resolved.resources.accelerators == resolved.target.plan.world_size == 128


def test_a_resolved_job_asks_for_no_more_than_its_cluster_has() -> None:
    resolved = fixtures.modeled_training_resolution()
    with pytest.raises(ValidationError, match="more than its cluster"):
        _rebuilt(resolved, resources=Resources(nodes=8, accelerators_per_node=16))


def test_a_resolved_target_plan_fits_its_cluster() -> None:
    target = fixtures.proxied_training_resolution().target
    with pytest.raises(ValidationError, match="the cluster has 8"):
        TrainingTarget.model_validate({**dict(target), "cluster": fixtures.one_node_cluster()})


def test_a_resolved_job_trains_the_target_on_the_ratio_the_request_sets() -> None:
    resolved = fixtures.proxied_training_resolution()
    target = dict(resolved.request.target)
    request = TrainingJobRequest.model_validate(
        {
            **dict(resolved.request),
            "target": TrainingTargetRequest.model_validate(
                {**target, "tokens_per_parameter": DEFAULT_TOKENS_PER_PARAMETER}
            ),
        }
    )
    user = _marks(resolved, target__training_tokens=Origin.USER)
    _rebuilt(resolved, request=request, origins=user)  # the fixture trains it on 20
    near = TrainingTargetRequest.model_validate({**target, "tokens_per_parameter": 20.1})
    _rebuilt(  # within the 1% tolerance
        resolved,
        request=TrainingJobRequest.model_validate({**dict(request), "target": near}),
        origins=user,
    )
    with pytest.raises(ValidationError, match="its tokens are user"):
        _rebuilt(resolved, request=request)
    off = TrainingTargetRequest.model_validate({**target, "tokens_per_parameter": 25.0})
    with pytest.raises(ValidationError, match="25 target tokens per parameter"):
        _rebuilt(
            resolved,
            request=TrainingJobRequest.model_validate({**dict(request), "target": off}),
            origins=user,
        )


def _with_proxy_request(resolved: ResolvedTrainingJob, **proxy: Any) -> TrainingJobRequest:
    request = resolved.request
    side = TrainingProxyRequest.model_validate({**dict(request.proxy), **proxy})
    return TrainingJobRequest.model_validate({**dict(request), "proxy": side})


def test_a_resolved_job_trains_the_proxy_on_the_ratio_the_request_sets() -> None:
    resolved = fixtures.proxied_training_resolution()
    rules = tuple(r for r in resolved.proxy_plan if r.rule is not ProxyRule.TOKENS_PER_PARAMETER)

    def given(ratio: float, steps: Origin = Origin.USER) -> ResolvedTrainingJob:
        return _rebuilt(
            resolved,
            request=_with_proxy_request(resolved, tokens_per_parameter=ratio),
            proxy_plan=rules,
            origins=_marks(resolved, proxy__steps=steps),
        )

    given(20.0)
    given(20.1)  # within the 1% tolerance
    with pytest.raises(ValidationError, match="its steps are user"):
        given(20.0, steps=Origin.DEFAULT)
    with pytest.raises(ValidationError, match="30 proxy tokens per parameter"):
        given(30.0)


def test_a_resolved_job_trains_the_proxy_on_the_tokens_the_request_sets() -> None:
    resolved = fixtures.proxied_training_resolution()
    proxy = _proxy_of(resolved)
    step = proxy.plan.tokens_per_step
    rules = tuple(r for r in resolved.proxy_plan if r.rule is not ProxyRule.TOKENS_PER_PARAMETER)

    def given(tokens: float, steps: Origin = Origin.USER) -> ResolvedTrainingJob:
        return _rebuilt(
            resolved,
            request=_with_proxy_request(resolved, training_tokens=_tokens(tokens)),
            proxy_plan=rules,
            origins=_marks(resolved, proxy__steps=steps),
        )

    given(proxy.steps * step)
    given(proxy.steps * step - step / 2)  # rounded up to a whole step
    with pytest.raises(ValidationError, match="proxy tokens"):
        given((proxy.steps - 1) * step)
    with pytest.raises(ValidationError, match="steps are user"):
        given(proxy.steps * step, steps=Origin.DEFAULT)


# Where the request sets each path a resolved training job keeps: its side and field.
_REQUEST_SETS = {
    "target.model": ("target", "model"),
    "target.cluster": ("target", "cluster"),
    "target.plan": ("target", "plan"),
    "target.training_tokens": ("target", "training_tokens"),
    "resources.nodes": ("target", "nodes"),
    "resources.accelerators_per_node": ("target", "accelerators_per_node"),
    "resources.time_limit": ("target", "time_limit"),
    "fidelity": (None, "fidelity"),
    "proxy.model": ("proxy", "model"),
    "proxy.plan": ("proxy", "plan"),
    "proxy.dataset": ("proxy", "dataset"),
    "proxy.tokenizer": ("proxy", "tokenizer"),
    "proxy.hyperparameters": ("proxy", "hyperparameters"),
    "proxy.seed": (None, "seed"),
    "time_budget": ("proxy", "time_budget"),
}


def _requesting(resolved: ResolvedTrainingJob, path: str, value: object) -> ResolvedTrainingJob:
    """``resolved`` with its request setting ``path`` to ``value``, marked user."""
    side, field = _REQUEST_SETS[path]
    request = resolved.request
    if side is None:
        request = TrainingJobRequest.model_validate({**dict(request), field: value})
    else:
        part: TrainingTargetRequest | TrainingProxyRequest = getattr(request, side)
        changed = type(part).model_validate({**dict(part), field: value})
        request = TrainingJobRequest.model_validate({**dict(request), side: changed})
    rules = tuple(r for r in resolved.proxy_plan if path not in r.fields)
    marks = _marks(resolved, **{path.replace(".", "__"): Origin.USER})
    return _rebuilt(resolved, request=request, proxy_plan=rules, origins=marks)


def _other(resolved: ResolvedTrainingJob, path: str) -> object:
    """A valid value for ``path`` other than ``resolved``'s."""
    proxy = _proxy_of(resolved)
    cluster = resolved.target.cluster
    others: dict[str, object] = {
        "target.model": fixtures.moe_model(),
        "target.cluster": ClusterSpec.model_validate({**dict(cluster), "name": "other"}),
        "target.plan": resolved.target.plan.model_copy(update={"seq_length": 4096}),
        "target.training_tokens": _tokens(1e12),
        "resources.nodes": 8,
        "resources.accelerators_per_node": 4,
        "resources.time_limit": _hours(48),
        "fidelity": Fidelity.SAMPLED,
        "proxy.model": fixtures.moe_model(),
        "proxy.plan": proxy.plan.model_copy(update={"seq_length": 256}),
        "proxy.dataset": proxy.dataset.model_copy(update={"split": "validation"}),
        "proxy.tokenizer": HfModelId("gpt2"),
        "proxy.hyperparameters": proxy.hyperparameters.model_copy(update={"learning_rate": 1e-4}),
        "proxy.seed": proxy.seed + 1,
        "time_budget": _hours(11),
    }
    return others[path]


@pytest.mark.parametrize("path", list(_REQUEST_SETS))
def test_a_resolved_job_keeps_each_value_the_request_sets(path: str) -> None:
    resolved = fixtures.proxied_training_resolution()
    if path == "resources.time_limit":  # the fixture sets none, so give one to keep
        limited = Resources(nodes=16, accelerators_per_node=8, time_limit=_hours(24))
        resolved = _rebuilt(resolved, resources=limited)
    kept = _get(resolved, path)
    assert _get(_requesting(resolved, path, kept), path) == kept  # validates: kept, marked user
    with pytest.raises(
        ValidationError, match=rf"the request sets '{re.escape(path)}', so it is kept"
    ):
        _requesting(resolved, path, _other(resolved, path))


def _get(resolved: ResolvedTrainingJob, path: str) -> object:
    """``resolved``'s value at ``path``."""
    if path == "proxy.seed":
        return _proxy_of(resolved).seed
    head, _, tail = path.partition(".")
    return getattr(getattr(resolved, head), tail) if tail else getattr(resolved, head)


def test_a_resolved_job_asks_for_no_more_nodes_than_its_cluster_has() -> None:
    resolved = fixtures.modeled_training_resolution()
    assert resolved.target.cluster.node_count == 16
    with pytest.raises(ValidationError, match="more than its cluster"):
        _rebuilt(resolved, resources=Resources(nodes=32, accelerators_per_node=4))


def test_a_resolved_job_marks_user_only_what_the_request_sets() -> None:
    resolved = fixtures.proxied_training_resolution()
    with pytest.raises(ValidationError, match="does not set it"):
        _rebuilt(resolved, origins=_marks(resolved, proxy__dataset=Origin.USER))
    with pytest.raises(ValidationError, match="does not set it"):
        _rebuilt(resolved, origins=_marks(resolved, resources__time_limit=Origin.USER))


def test_an_estimate_must_fit_its_accelerators() -> None:
    estimate = fixtures.proxied_training_resolution().target_estimate
    tight = fixtures.multi_rack_cluster()
    preset = fixtures.large_dense_preset()
    no_split = ParallelPlan(
        data_parallel_size=128, micro_batch_size=1, global_batch_size=128, seq_length=8192
    )
    memory = FakePerformanceModel().memory(preset.model, no_split, tight)
    assert not memory.fits
    with pytest.raises(ValidationError, match="must fit"):
        Estimate(parameters=estimate.parameters, run=estimate.run, memory=memory)


@pytest.mark.parametrize(
    "parameters",
    [
        Value(magnitude=1e6, unit=Unit.ONE, provenance=Provenance.ASSUMED),
        Value(magnitude=1e6, unit=Unit.PERCENT, provenance=Provenance.MODELED),
        Value(magnitude=0.5, unit=Unit.ONE, provenance=Provenance.MODELED),
    ],
)
def test_an_estimate_counts_parameters_as_a_modeled_count(parameters: Value) -> None:
    estimate = fixtures.proxied_training_resolution().target_estimate
    with pytest.raises(ValidationError, match="parameter count"):
        Estimate(parameters=parameters, run=estimate.run, memory=estimate.memory)


def _ratio(magnitude: float) -> Value:
    return Value(magnitude=magnitude, unit=Unit.ONE, provenance=Provenance.MODELED)


def test_a_conflict_uses_another_value_than_the_rules_in_the_same_dimension() -> None:
    Conflict(rule=ProxyRule.TOKENS_PER_PARAMETER, default=_ratio(20), used=_ratio(5), reason="r")
    with pytest.raises(ValidationError, match="the rule's own"):
        Conflict(
            rule=ProxyRule.TOKENS_PER_PARAMETER, default=_ratio(20), used=_ratio(20), reason="r"
        )
    with pytest.raises(ValidationError, match="the rule's own"):
        Conflict(
            rule=ProxyRule.TIME_BUDGET,
            default=_hours(1),
            used=Value(magnitude=60, unit=Unit.MIN, provenance=Provenance.MODELED),
            reason="r",
        )
    with pytest.raises(ValidationError, match="different things"):
        Conflict(rule=ProxyRule.TIME_BUDGET, default=_hours(1), used=_ratio(5), reason="r")


def test_a_rule_application_sets_at_least_one_non_blank_field() -> None:
    with pytest.raises(ValidationError, match="fields"):
        RuleApplication(rule=ProxyRule.FIT_HOST, fields=(), note="n")
    with pytest.raises(ValidationError, match="fields"):
        RuleApplication(rule=ProxyRule.FIT_HOST, fields=(" ",), note="n")


def test_a_rule_application_names_each_field_once() -> None:
    with pytest.raises(ValidationError, match="names a field twice"):
        RuleApplication(rule=ProxyRule.FIT_HOST, fields=("proxy.model", "proxy.model"), note="n")


def test_a_rule_application_links_values_of_one_dimension() -> None:
    rule = fixtures.proxied_training_resolution().proxy_plan[0]
    assert rule.rule is ProxyRule.SCALE_BATCH
    assert rule.target is not None and rule.proxy is not None
    assert (rule.target.magnitude, rule.proxy.magnitude) == (2048 * 8192, 32 * 512)
    with pytest.raises(ValidationError, match="measure different things"):
        RuleApplication(
            rule=ProxyRule.FIT_HOST, target=_ratio(5), proxy=_hours(1), fields=("x",), note="n"
        )


def test_a_conflict_counts_a_value_equal_but_for_rounding_as_the_rules_own() -> None:
    with pytest.raises(ValidationError, match="the rule's own"):
        Conflict(
            rule=ProxyRule.TOKENS_PER_PARAMETER,
            default=_ratio(0.1 + 0.2),
            used=_ratio(0.3),
            reason="r",
        )


def test_a_target_estimate_runs_the_targets_tokens() -> None:
    resolved = fixtures.proxied_training_resolution()
    target = resolved.target
    half = _tokens(target.training_tokens.magnitude / 2)
    with pytest.raises(ValidationError, match="target estimate runs"):
        _rebuilt(
            resolved,
            target=TrainingTarget.model_validate({**dict(target), "training_tokens": half}),
        )


def test_an_infeasible_request_names_another_as_the_nearest() -> None:
    request = fixtures.oversized_proxy_training_request()
    with pytest.raises(ValidationError, match="nearest"):
        Infeasible(request=request, reason="too big", nearest=request)


# The fixtures


def test_the_fixtures_follow_architecture_section_8() -> None:
    preset = fixtures.preset_training_resolution()
    assert preset.origin("target", "model") is Origin.PRESET
    assert {c.rule for c in preset.conflicts} == {ProxyRule.TOKENS_PER_PARAMETER}
    host = fixtures.host_budget_training_resolution()
    assert host.target.model == _proxy_of(host).model
    proxied = fixtures.proxied_training_resolution()
    estimate = proxied.proxy_estimate
    assert estimate is not None and estimate.run.time.to(Unit.H).magnitude < 1
    assert proxied.origin("target", "training_tokens") is Origin.DEFAULT
    assert not proxied.conflicts
    conflicting = fixtures.conflicting_budget_training_resolution()
    assert {c.rule for c in conflicting.conflicts} == {ProxyRule.TOKENS_PER_PARAMETER}


# The fake resolver and its conformance


def test_the_fake_resolver_passes_conformance() -> None:
    check_resolver(FakeResolver())


def test_the_fake_resolver_satisfies_the_protocol() -> None:
    resolver: Resolver = FakeResolver()
    result = resolver.resolve(fixtures.proxied_training_request(), RunId("run-9"))
    assert isinstance(result, ResolvedTrainingJob)
    assert _proxy_of(result).run_id == RunId("run-9")


def test_the_fake_resolver_refuses_a_request_it_does_not_know() -> None:
    with pytest.raises(ValueError, match="only the request fixtures"):
        FakeResolver().resolve(TrainingJobRequest(seed=99), RunId("run-1"))


type _Change = Callable[[JobRequest, ResolvedJob | Infeasible], ResolvedJob | Infeasible]


class _Broken:
    """The fake resolver, with each result passed through ``change``."""

    def __init__(self, change: _Change) -> None:
        self._fake = FakeResolver()
        self._change = change

    def resolve(self, request: JobRequest, run_id: RunId) -> ResolvedJob | Infeasible:
        return self._change(request, self._fake.resolve(request, run_id))


def _on(
    fixture: JobRequest, change: Callable[[ResolvedTrainingJob], ResolvedJob | Infeasible]
) -> _Change:
    def changed(request: JobRequest, result: ResolvedJob | Infeasible) -> ResolvedJob | Infeasible:
        if request != fixture or not isinstance(result, ResolvedTrainingJob):
            return result
        return change(result)

    return changed


def _on_checkpoint_job(fixture: JobRequest, **changes: object) -> _Change:
    """Changes job fields of the fixture's eval or serving resolution."""

    def changed(request: JobRequest, result: ResolvedJob | Infeasible) -> ResolvedJob | Infeasible:
        if request != fixture or not isinstance(result, ResolvedEvalJob | ResolvedServingJob):
            return result
        proxy = result.proxy.model_validate({**dict(result.proxy), **changes})
        return result.model_validate({**dict(result), "proxy": proxy})

    return changed


def _infeasible(result: ResolvedTrainingJob) -> Infeasible:
    return Infeasible(
        request=result.request, reason="no", nearest=fixtures.default_proxy_training_request()
    )


def _other_request(result: ResolvedTrainingJob) -> ResolvedTrainingJob:
    request = TrainingJobRequest.model_validate({**dict(result.request), "seed": 42})
    seed = _marks(result, proxy__seed=Origin.USER)
    proxy = TrainingJob.model_validate({**dict(_proxy_of(result)), "seed": 42})
    return _rebuilt(result, request=request, proxy=proxy, origins=seed)


def _another_preset_plan(result: ResolvedTrainingJob) -> ResolvedTrainingJob:
    plan = ParallelPlan.model_validate(
        {**dict(result.target.plan), "pipeline_model_parallel_size": 2, "data_parallel_size": 8}
    )
    return _rebuilt(
        result, target=TrainingTarget.model_validate({**dict(result.target), "plan": plan})
    )


def _target_unlike_proxy(result: ResolvedTrainingJob) -> ResolvedTrainingJob:
    plan = ParallelPlan(micro_batch_size=4, global_batch_size=32, seq_length=512)
    return _rebuilt(
        result, target=TrainingTarget.model_validate({**dict(result.target), "plan": plan})
    )


def _run(model: ModelSpec, plan: ParallelPlan, cluster: ClusterSpec, tokens: float) -> RunEstimate:
    return FakePerformanceModel().training_run(
        model,
        plan,
        cluster,
        cluster.placement(
            nodes=tuple(range(cluster.node_count)),
            accelerators_per_node=cluster.node.accelerators_per_node,
        ),
        fixtures.h100_calibration(),
        Value(magnitude=tokens, unit=Unit.TOKENS, provenance=Provenance.MODELED),
    )


def _target_off_the_host(result: ResolvedTrainingJob) -> ResolvedTrainingJob:
    cluster = fixtures.one_node_cluster()
    return _rebuilt(
        result, target=TrainingTarget.model_validate({**dict(result.target), "cluster": cluster})
    )


def _off_default_ratio(result: ResolvedTrainingJob) -> ResolvedTrainingJob:
    estimate = result.target_estimate
    count = 30 * estimate.parameters.magnitude
    tokens = Value(magnitude=count, unit=Unit.TOKENS, provenance=Provenance.MODELED)
    target = result.target
    run = _run(target.model, target.plan, target.cluster, count)
    return _rebuilt(
        result,
        target=TrainingTarget.model_validate({**dict(target), "training_tokens": tokens}),
        target_estimate=Estimate.model_validate({**dict(estimate), "run": run}),
    )


def _half_the_proxy_steps(result: ResolvedTrainingJob) -> ResolvedTrainingJob:
    proxy = _proxy_of(result)
    estimate = result.proxy_estimate
    assert estimate is not None
    steps = proxy.steps // 2
    host = fixtures.desktop_cluster()
    run = FakePerformanceModel().training_run(
        proxy.model,
        proxy.plan,
        host,
        host.placement(nodes=(0,), accelerators_per_node=1),
        fixtures.h100_calibration(),
        Value(
            magnitude=steps * proxy.plan.tokens_per_step,
            unit=Unit.TOKENS,
            provenance=Provenance.MODELED,
        ),
    )
    return _rebuilt(
        result,
        proxy=TrainingJob.model_validate({**dict(proxy), "steps": steps}),
        proxy_estimate=Estimate(parameters=estimate.parameters, run=run, memory=estimate.memory),
    )


def _misreported_conflict(result: ResolvedTrainingJob) -> ResolvedTrainingJob:
    conflict = Conflict.model_validate({**dict(result.conflicts[0]), "used": _ratio(30)})
    return _rebuilt(result, conflicts=(conflict,))


def _unreported_conflict(result: ResolvedTrainingJob) -> ResolvedTrainingJob:
    return _rebuilt(result, conflicts=())


class _Unstable:
    """A resolver whose seed changes each time it resolves."""

    def __init__(self) -> None:
        self._fake = FakeResolver()
        self._calls = 0

    def resolve(self, request: JobRequest, run_id: RunId) -> ResolvedJob | Infeasible:
        self._calls += 1
        result = self._fake.resolve(request, run_id)
        if not isinstance(result, ResolvedTrainingJob) or result.proxy is None:
            return result
        proxy = TrainingJob.model_validate({**dict(result.proxy), "seed": self._calls})
        return _rebuilt(result, proxy=proxy)


class _RunIdSensitive:
    """Resolves only under the fixtures' run ID, or changes the seed under another."""

    def __init__(self, *, refuse: bool) -> None:
        self._fake = FakeResolver()
        self._refuse = refuse

    def resolve(self, request: JobRequest, run_id: RunId) -> ResolvedJob | Infeasible:
        result = self._fake.resolve(request, run_id)
        if run_id == fixtures.RESOLVER_RUN_ID or not isinstance(result, ResolvedTrainingJob):
            return result
        if result.proxy is None:
            return result
        if self._refuse:
            return _infeasible(result)
        proxy = TrainingJob.model_validate({**dict(result.proxy), "seed": 99})
        return _rebuilt(result, proxy=proxy)


def _derived_preset_plan(result: ResolvedTrainingJob) -> ResolvedTrainingJob:
    return _rebuilt(result, origins=_marks(result, target__plan=Origin.DERIVED))


def _sampled(result: ResolvedTrainingJob) -> ResolvedTrainingJob:
    return _rebuilt(result, fidelity=Fidelity.SAMPLED)


class _FixedRunId:
    def __init__(self) -> None:
        self._fake = FakeResolver()

    def resolve(self, request: JobRequest, run_id: RunId) -> ResolvedJob | Infeasible:
        return self._fake.resolve(request, RunId("run-1"))


class _InfeasibleNearest:
    """Gives the oversized request a nearest one it also finds infeasible."""

    def __init__(self) -> None:
        self._fake = FakeResolver()
        self._dead_end = TrainingJobRequest.model_validate(
            {**dict(fixtures.oversized_proxy_training_request()), "seed": 5}
        )

    def resolve(self, request: JobRequest, run_id: RunId) -> ResolvedJob | Infeasible:
        if request == self._dead_end:
            return Infeasible(
                request=request, reason="no", nearest=fixtures.oversized_proxy_training_request()
            )
        result = self._fake.resolve(request, run_id)
        if isinstance(result, Infeasible):
            return Infeasible(request=request, reason=result.reason, nearest=self._dead_end)
        return result


_BROKEN: list[tuple[str, Resolver, str]] = [
    (
        "another request",
        _Broken(_on(fixtures.proxied_training_request(), _other_request)),
        "another request",
    ),
    (
        "infeasible",
        _Broken(_on(fixtures.proxied_training_request(), _infeasible)),
        "gives a Infeasible",
    ),
    ("unstable", _Unstable(), "differently twice"),
    ("fixed run ID", _FixedRunId(), "under the ID given"),
    ("infeasible by run ID", _RunIdSensitive(refuse=True), "by its run ID"),
    ("changed by run ID", _RunIdSensitive(refuse=False), "otherwise by its run ID"),
    (
        "target off the host",
        _Broken(_on(fixtures.host_budget_training_request(), _target_off_the_host)),
        "target is not the proxy",
    ),
    (
        "preset not applied",
        _Broken(_on(fixtures.preset_training_request(), _derived_preset_plan)),
        "from the preset",
    ),
    (
        "eval model not from the checkpoint",
        _Broken(_on_checkpoint_job(fixtures.eval_request(), model=fixtures.moe_model())),
        "its model from the checkpoint's run",
    ),
    (
        "eval tokenizer not from the checkpoint",
        _Broken(_on_checkpoint_job(fixtures.eval_request(), tokenizer=HfModelId("gpt2"))),
        "its tokenizer from the checkpoint's run",
    ),
    (
        "serving short of the model's context",
        _Broken(_on_checkpoint_job(fixtures.serving_job_request(), max_model_len=512)),
        "max_model_len to 512, not 1024, its model's context",
    ),
    ("fidelity", _Broken(_on(fixtures.preset_training_request(), _sampled)), "runs at sampled"),
    ("dead-end nearest", _InfeasibleNearest(), "infeasible too"),
    (
        "another preset",
        _Broken(_on(fixtures.preset_training_request(), _another_preset_plan)),
        "another preset",
    ),
    (
        "target unlike proxy",
        _Broken(_on(fixtures.host_budget_training_request(), _target_unlike_proxy)),
        "target is not the proxy",
    ),
    (
        "off default ratio",
        _Broken(_on(fixtures.proxied_training_request(), _off_default_ratio)),
        "30 tokens per parameter",
    ),
    (
        "proxy ratio not kept",
        _Broken(_on(fixtures.proxied_training_request(), _half_the_proxy_steps)),
        "trains the proxy on",
    ),
    (
        "misreported conflict",
        _Broken(_on(fixtures.preset_training_request(), _misreported_conflict)),
        "does not train",
    ),
    (
        "unreported conflict",
        _Broken(_on(fixtures.conflicting_budget_training_request(), _unreported_conflict)),
        "relaxes",
    ),
]


@pytest.mark.parametrize(
    ("resolver", "message"), [(r, m) for _, r, m in _BROKEN], ids=[n for n, _, _ in _BROKEN]
)
def test_check_resolver_catches_a_resolver_breaking_a_rule(
    resolver: Resolver, message: str
) -> None:
    with pytest.raises(AssertionError, match=message):
        check_resolver(resolver)


# Eval and serving


_REQUESTS: TypeAdapter[JobRequest] = TypeAdapter(JobRequest)
_RESOLVED: TypeAdapter[ResolvedJob] = TypeAdapter(ResolvedJob)


@pytest.mark.parametrize(
    "request_",
    [fixtures.proxied_training_request(), fixtures.eval_request(), fixtures.serving_job_request()],
)
def test_any_request_reads_back_as_its_kind(request_: JobRequest) -> None:
    back = _REQUESTS.validate_json(request_.model_dump_json())
    assert type(back) is type(request_)
    assert back == request_


@pytest.mark.parametrize(
    "resolved",
    [
        fixtures.proxied_training_resolution(),
        fixtures.eval_resolution(),
        fixtures.serving_resolution(),
    ],
)
def test_any_resolved_job_reads_back_as_its_kind(resolved: ResolvedJob) -> None:
    back = _RESOLVED.validate_json(resolved.model_dump_json())
    assert type(back) is type(resolved)
    assert back == resolved


def test_a_request_of_an_unknown_kind_is_refused() -> None:
    with pytest.raises(ValidationError, match="kind"):
        _REQUESTS.validate_json('{"kind": "sweep"}')


def _eval_request(**changes: Any) -> EvalJobRequest:
    return EvalJobRequest.model_validate({**dict(fixtures.eval_request()), **changes})


def test_an_eval_request_needs_only_a_checkpoint() -> None:
    request = EvalJobRequest(checkpoint=CheckpointRef(run_id=RunId("run-2"), step=1))
    assert (request.plan, request.suite, request.tasks, request.steps) == (None, None, None, None)


def test_an_eval_request_refuses_a_task_or_dataset_named_twice_or_no_tasks() -> None:
    with pytest.raises(ValidationError, match="task twice"):
        _eval_request(tasks=("a", "a"))
    source = fixtures.wikitext_source()
    with pytest.raises(ValidationError, match="dataset twice"):
        _eval_request(datasets=(source, source))
    with pytest.raises(ValidationError, match="tasks"):
        _eval_request(tasks=())


def test_an_eval_request_refuses_a_plan_for_more_than_one_device() -> None:
    plan = ParallelPlan(data_parallel_size=2, micro_batch_size=1, global_batch_size=2, seq_length=8)
    with pytest.raises(ValidationError, match="one device"):
        _eval_request(plan=plan)


def test_a_serving_request_refuses_a_layout_for_more_than_one_device() -> None:
    with pytest.raises(ValidationError, match="one device"):
        ServingJobRequest(
            checkpoint=CheckpointRef(run_id=RunId("run-2"), step=1),
            layout=ServingLayout(tensor_parallel_size=2),
        )


def test_a_serving_request_refuses_limits_below_one() -> None:
    checkpoint = CheckpointRef(run_id=RunId("run-2"), step=1)
    with pytest.raises(ValidationError, match="max_num_seqs"):
        ServingJobRequest(checkpoint=checkpoint, max_num_seqs=0)
    with pytest.raises(ValidationError, match="max_model_len"):
        ServingJobRequest(checkpoint=checkpoint, max_model_len=0)


def _eval(resolved: ResolvedEvalJob, **changes: Any) -> ResolvedEvalJob:
    return ResolvedEvalJob.model_validate({**dict(resolved), **changes})


def _eval_marks(
    resolved: ResolvedEvalJob | ResolvedServingJob, **changes: Origin | None
) -> FrozenMap[Origin]:
    origins = dict(resolved.origins)
    for key, origin in changes.items():
        if origin is None:
            del origins[f"proxy.{key}"]
        else:
            origins[f"proxy.{key}"] = origin
    return FrozenMap(origins)


def test_a_resolved_eval_marks_every_job_field_but_its_kind_and_run_id() -> None:
    resolved = fixtures.eval_resolution()
    fields = {f"proxy.{f}" for f in EvalJob.model_fields} - {"proxy.kind", "proxy.run_id"}
    assert set(resolved.origins) == fields
    with pytest.raises(ValidationError, match="marks missing"):
        _eval(resolved, origins=_eval_marks(resolved, seed=None))


def test_a_resolved_eval_keeps_what_the_request_sets() -> None:
    resolved = fixtures.eval_resolution()
    assert resolved.origin("proxy", "suite") is Origin.USER
    other = EvalJob.model_validate({**dict(resolved.proxy), "suite": "another"})
    with pytest.raises(ValidationError, match=r"proxy\.suite"):
        _eval(resolved, proxy=other)
    moved = CheckpointRef(run_id=RunId("run-2"), step=9)
    with pytest.raises(ValidationError, match=r"proxy\.checkpoint"):
        _eval(resolved, proxy=EvalJob.model_validate({**dict(resolved.proxy), "checkpoint": moved}))


def test_a_resolved_eval_marks_user_only_what_the_request_sets() -> None:
    resolved = fixtures.eval_resolution()
    with pytest.raises(ValidationError, match="does not set it"):
        _eval(resolved, origins=_eval_marks(resolved, steps=Origin.USER))


def test_a_resolved_eval_derives_its_model_by_a_rule() -> None:
    resolved = fixtures.eval_resolution()
    assert resolved.proxy_plan[0].rule is ProxyRule.FROM_CHECKPOINT
    with pytest.raises(ValidationError, match="no rule"):
        _eval(resolved, proxy_plan=resolved.proxy_plan[1:])


def test_a_resolved_serving_job_keeps_what_the_request_sets() -> None:
    resolved = fixtures.serving_resolution()
    assert resolved.origin("proxy", "max_num_seqs") is Origin.USER
    other = ServingJob.model_validate({**dict(resolved.proxy), "max_num_seqs": 4})
    with pytest.raises(ValidationError, match=r"proxy\.max_num_seqs"):
        ResolvedServingJob.model_validate({**dict(resolved), "proxy": other})
    with pytest.raises(ValidationError, match="marks missing"):
        ResolvedServingJob.model_validate(
            {**dict(resolved), "origins": _eval_marks(resolved, layout=None)}
        )


def test_the_fake_resolver_resolves_an_eval_and_a_serving_job_under_the_run_id() -> None:
    fake = FakeResolver()
    for request in (fixtures.eval_request(), fixtures.serving_job_request()):
        result = fake.resolve(request, RunId("run-8"))
        assert isinstance(result, ResolvedEvalJob | ResolvedServingJob)
        assert result.proxy.run_id == RunId("run-8")
        assert result.proxy.checkpoint == request.checkpoint


def test_a_run_record_stores_a_resolved_eval() -> None:
    record = RunRecord.capture(RunId("run-1"), 0, {}, resolved_request=fixtures.eval_resolution())
    back = RunRecord.model_validate_json(record.model_dump_json())
    assert isinstance(back.resolved_request, ResolvedEvalJob)
    assert back.resolved_request == fixtures.eval_resolution()


@pytest.mark.parametrize(
    ("request_type", "job_type"), [(EvalJobRequest, EvalJob), (ServingJobRequest, ServingJob)]
)
def test_every_eval_or_serving_request_field_is_a_field_of_its_job(
    request_type: type[EvalJobRequest | ServingJobRequest],
    job_type: type[EvalJob | ServingJob],
) -> None:
    assert set(request_type.model_fields) <= set(job_type.model_fields)
    assert {"run_id", "model", "tokenizer"}.isdisjoint(request_type.model_fields)


def test_a_resolved_eval_keeps_a_plan_the_request_sets() -> None:
    plan = ParallelPlan(micro_batch_size=2, global_batch_size=2, seq_length=64)
    request = _eval_request(plan=plan)
    resolved = fixtures.eval_resolution()
    proxy = EvalJob.model_validate({**dict(resolved.proxy), "plan": plan})
    rules = tuple(r for r in resolved.proxy_plan if "proxy.plan" not in r.fields)
    marks = _eval_marks(resolved, plan=Origin.USER)
    kept = _eval(resolved, request=request, proxy=proxy, origins=marks, proxy_plan=rules)
    assert kept.origin("proxy", "plan") is Origin.USER
    with pytest.raises(ValidationError, match=r"proxy\.plan"):
        _eval(resolved, request=request, origins=marks, proxy_plan=rules)


def test_an_infeasible_request_has_a_nearest_request_of_its_kind() -> None:
    infeasible = fixtures.oversized_proxy_infeasible()
    with pytest.raises(ValidationError, match="another kind"):
        Infeasible.model_validate({**dict(infeasible), "nearest": fixtures.eval_request()})
