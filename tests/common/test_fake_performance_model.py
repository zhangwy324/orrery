import itertools
from typing import Any

import pytest

from orrery.common import (
    Calibration,
    ClusterSpec,
    FactoryModel,
    FactoryRef,
    FakePerformanceModel,
    FrozenMap,
    HfModelId,
    HuggingFaceModel,
    KnobRole,
    ModelSpec,
    ParallelPlan,
    PerformanceModel,
    Placement,
    Precision,
    Provenance,
    RunEstimate,
    ScalingKnob,
    StepCost,
    Unit,
    Value,
    check_performance_model,
    fixtures,
    freeze_json,
)

_FAKE = FakePerformanceModel()


def _plan(**fields: Any) -> ParallelPlan:
    base: dict[str, Any] = {
        "data_parallel_size": 8,
        "micro_batch_size": 1,
        "global_batch_size": 64,
        "seq_length": 1024,
    }
    return ParallelPlan(**{**base, **fields})


def _node() -> tuple[ClusterSpec, Placement]:
    cluster = fixtures.one_node_cluster()
    return cluster, cluster.placement(nodes=(0,), accelerators_per_node=8)


def _step(model: ModelSpec | None = None, plan: ParallelPlan | None = None) -> StepCost:
    cluster, placement = _node()
    return _FAKE.training_step(
        model or fixtures.tiny_dense_model(),
        plan or _plan(),
        cluster,
        placement,
        fixtures.h100_calibration(),
    )


def _tokens(count: float, unit: Unit = Unit.TOKENS) -> Value:
    return Value(magnitude=count, unit=unit, provenance=Provenance.ASSUMED)


def test_the_fake_keeps_the_performance_model_contract() -> None:
    model: PerformanceModel = _FAKE
    check_performance_model(model)


def test_a_larger_model_takes_longer_per_step() -> None:
    tiny = _step(fixtures.tiny_dense_model())
    large = _step(fixtures.large_dense_model())
    assert large.total.magnitude > 1000 * tiny.total.magnitude
    assert large.compute.magnitude > tiny.compute.magnitude


def test_moe_compute_counts_only_the_active_experts() -> None:
    config = fixtures.moe_model().config
    assert isinstance(config, FrozenMap)
    all_active = HuggingFaceModel(config=freeze_json({**config, "num_experts_per_tok": 8}))
    assert _step(all_active).compute.magnitude > 2 * _step(fixtures.moe_model()).compute.magnitude


def test_only_a_pipeline_has_a_bubble() -> None:
    assert _step(plan=_plan()).bubble.magnitude == 0
    piped = _step(
        plan=_plan(data_parallel_size=4, pipeline_model_parallel_size=2, global_batch_size=32)
    )
    assert piped.bubble.magnitude > 0


def test_more_microbatches_shrink_the_bubble() -> None:
    few = _plan(data_parallel_size=4, pipeline_model_parallel_size=2, global_batch_size=8)
    many = _plan(data_parallel_size=4, pipeline_model_parallel_size=2, global_batch_size=64)
    few_step, many_step = _step(plan=few), _step(plan=many)
    assert few_step.bubble.magnitude / few_step.compute.magnitude > (
        many_step.bubble.magnitude / many_step.compute.magnitude
    )


def test_communication_is_split_by_collective_in_its_derivation() -> None:
    step = _step(
        plan=_plan(data_parallel_size=4, tensor_model_parallel_size=2, global_batch_size=32)
    )
    derivation = step.communication.derivation
    assert derivation is not None
    assert sorted(derivation.inputs) == ["data_parallel", "tensor_parallel"]
    assert step.communication.magnitude == pytest.approx(
        sum(v.magnitude for v in derivation.inputs.values())
    )


def test_one_accelerator_does_not_communicate() -> None:
    cluster = fixtures.one_node_cluster()
    step = _FAKE.training_step(
        fixtures.tiny_dense_model(),
        _plan(data_parallel_size=1, global_batch_size=8),
        cluster,
        cluster.placement(nodes=(0,), accelerators_per_node=1),
        fixtures.h100_calibration(),
    )
    assert step.communication.magnitude == 0
    assert step.communication.derivation is not None
    assert step.communication.derivation.inputs == {}


def test_a_faster_precision_computes_faster() -> None:
    bf16 = _step(plan=_plan(precision=Precision.BF16))
    fp8 = _step(plan=_plan(precision=Precision.FP8))
    assert fp8.compute.magnitude == pytest.approx(bf16.compute.magnitude / 2)


def test_zero_sharding_speeds_the_optimizer_step() -> None:
    # Weights and gradients (2 + 2 bytes) stay whole under ZeRO-1; the 12 bytes of
    # optimizer state split over the 8 data-parallel ranks.
    assert _step(plan=_plan(zero_stage=1)).optimizer.magnitude == pytest.approx(
        _step(plan=_plan(zero_stage=0)).optimizer.magnitude * (2 + 2 + 12 / 8) / 16
    )


def test_a_factory_model_is_sized_by_its_scaling_knobs() -> None:
    def factory(width: int) -> FactoryModel:
        return FactoryModel(
            factory=FactoryRef("my_models.attention:build"),
            config=freeze_json({"d_model": width, "n_layers": 4, "vocab": 32000}),
            scaling_knobs=(
                ScalingKnob(role=KnobRole.WIDTH, key="d_model"),
                ScalingKnob(role=KnobRole.DEPTH, key="n_layers"),
                ScalingKnob(role=KnobRole.VOCAB, key="vocab"),
            ),
        )

    assert _step(factory(1024)).compute.magnitude > _step(factory(256)).compute.magnitude


def _every_value(value: Value) -> list[Value]:
    found = [value]
    if value.derivation is not None:
        for child in value.derivation.inputs.values():
            found.extend(_every_value(child))
    return found


def test_every_number_the_fake_derives_says_it_is_fake() -> None:
    run = fixtures.large_dense_run_estimate()
    step = run.step
    tops = [
        *step.parts,
        step.total,
        step.mfu,
        run.time,
        run.accelerator_time,
        run.flop,
        run.throughput,
    ]
    for value in itertools.chain.from_iterable(_every_value(v) for v in tops):
        if value.provenance is Provenance.MODELED:
            assert value.derivation is not None
            assert value.derivation.formula.startswith("fake: ")


def test_a_run_covers_its_tokens_in_whole_steps() -> None:
    cluster, placement = _node()
    plan = _plan()
    args = (fixtures.tiny_dense_model(), plan, cluster, placement, fixtures.h100_calibration())
    run: RunEstimate = _FAKE.training_run(*args, _tokens(plan.tokens_per_step * 10 + 1))
    assert run.steps == 11
    assert _FAKE.training_run(*args, _tokens(1)).steps == 1
    assert _FAKE.training_run(*args, _tokens(plan.tokens_per_step * 10)).steps == 10


@pytest.mark.parametrize("tokens", [_tokens(0.0), _tokens(1e9, Unit.S)])
def test_a_run_needs_a_positive_token_count(tokens: Value) -> None:
    cluster, placement = _node()
    with pytest.raises(ValueError, match="positive count of tokens"):
        _FAKE.training_run(
            fixtures.tiny_dense_model(),
            _plan(),
            cluster,
            placement,
            fixtures.h100_calibration(),
            tokens,
        )


def _refusal(
    model: ModelSpec | None = None,
    plan: ParallelPlan | None = None,
    placement: Placement | None = None,
    calibration: Calibration | None = None,
) -> None:
    cluster, own = _node()
    _FAKE.training_step(
        model or fixtures.tiny_dense_model(),
        plan or _plan(),
        cluster,
        placement or own,
        calibration or fixtures.h100_calibration(),
    )


def test_the_fake_cannot_size_a_model_given_by_hub_id() -> None:
    with pytest.raises(ValueError, match="hub id"):
        _refusal(model=HuggingFaceModel(model_id=HfModelId("meta-llama/Meta-Llama-3-70B")))


def test_the_fake_needs_the_size_keys_of_a_config() -> None:
    with pytest.raises(ValueError, match="'hidden_size'"):
        _refusal(model=HuggingFaceModel(config=freeze_json({"num_hidden_layers": 2})))


def test_the_fake_needs_width_depth_and_vocab_knobs() -> None:
    model = FactoryModel(
        factory=FactoryRef("my_models.attention:build"),
        config=freeze_json({"d_model": 256}),
        scaling_knobs=(ScalingKnob(role=KnobRole.WIDTH, key="d_model"),),
    )
    with pytest.raises(ValueError, match="needs a depth scaling knob"):
        _refusal(model=model)


def test_the_placement_must_hold_the_plan() -> None:
    cluster = fixtures.one_node_cluster()
    with pytest.raises(ValueError, match="holds 4 accelerators, the plan needs 8"):
        _refusal(placement=cluster.placement(nodes=(0,), accelerators_per_node=4))


def test_the_placement_must_be_on_the_cluster() -> None:
    with pytest.raises(ValueError, match="placement is on 'multi-rack', not 'one-node'"):
        _refusal(placement=fixtures.large_dense_placement())


@pytest.mark.parametrize("precision", [Precision.FP4, Precision.INT8])
def test_the_fake_needs_a_flop_peak_at_the_plan_precision(precision: Precision) -> None:
    with pytest.raises(ValueError, match=f"no {precision} FLOP peak"):
        _refusal(plan=_plan(precision=precision))


def test_mfu_is_the_fixed_efficiency_scaled_by_the_compute_share() -> None:
    for step in (_step(), fixtures.large_dense_step_cost()):
        assert step.mfu.magnitude == pytest.approx(
            0.5 * step.compute.magnitude / step.total.magnitude  # the fake's fixed efficiency
        )


def test_the_preset_runs_at_a_plausible_mfu() -> None:
    assert 0.3 < fixtures.large_dense_step_cost().mfu.magnitude < 0.5


@pytest.mark.parametrize(
    ("plan", "dimensions"),
    [
        (_plan(data_parallel_size=1, global_batch_size=8), 0),
        (_plan(), 1),
        (_plan(data_parallel_size=4, tensor_model_parallel_size=2, global_batch_size=32), 2),
    ],
)
def test_each_parallel_dimension_in_use_costs_a_share_of_compute(
    plan: ParallelPlan, dimensions: int
) -> None:
    cluster = fixtures.one_node_cluster()
    step = _FAKE.training_step(
        fixtures.tiny_dense_model(),
        plan,
        cluster,
        cluster.placement(nodes=(0,), accelerators_per_node=plan.world_size),
        fixtures.h100_calibration(),
    )
    assert step.communication.magnitude == pytest.approx(0.05 * dimensions * step.compute.magnitude)


def test_interleaved_pipeline_stages_halve_the_bubble() -> None:
    plain = _plan(data_parallel_size=4, pipeline_model_parallel_size=2, global_batch_size=32)
    interleaved = plain.model_copy(update={"virtual_pipeline_model_parallel_size": 2})
    assert _step(plan=interleaved).bubble.magnitude == pytest.approx(
        _step(plan=plain).bubble.magnitude / 2
    )


def test_optimizer_time_follows_the_state_each_accelerator_holds() -> None:
    cluster = fixtures.one_node_cluster()
    expert_plan = _plan(data_parallel_size=8, expert_model_parallel_size=8, zero_stage=1)
    placement = cluster.placement(nodes=(0,), accelerators_per_node=8)
    for plan in (expert_plan, expert_plan.model_copy(update={"zero_stage": 0})):
        step = _FAKE.training_step(
            fixtures.moe_model(), plan, cluster, placement, fixtures.h100_calibration()
        )
        peak = _FAKE.memory(fixtures.moe_model(), plan, cluster).peak
        held = sum(v.magnitude for v in (peak.parameters, peak.gradients, peak.optimizer_state))
        assert step.optimizer.magnitude == pytest.approx(held / 3.35e12)


def test_exact_arithmetic_carries_no_band() -> None:
    derivation = fixtures.large_dense_step_cost().compute.derivation
    assert derivation is not None
    assert derivation.inputs["flop"].band is None
    assert derivation.inputs["placement_peak"].band is None


def test_the_fake_refuses_experts_it_cannot_read() -> None:
    with pytest.raises(ValueError, match="num_local_experts"):
        _refusal(
            model=HuggingFaceModel(
                config=freeze_json(
                    {
                        "hidden_size": 256,
                        "num_hidden_layers": 2,
                        "num_attention_heads": 4,
                        "vocab_size": 1000,
                        "n_routed_experts": 64,
                    }
                )
            )
        )


def test_the_fake_bands_its_estimates_twenty_percent_either_way() -> None:
    run = fixtures.large_dense_run_estimate()
    step = run.step
    for value in (
        *step.parts,
        step.total,
        step.mfu,
        run.time,
        run.accelerator_time,
        run.flop,
        run.throughput,
    ):
        assert value.band == pytest.approx((0.8 * value.magnitude, 1.2 * value.magnitude))


def test_a_pipeline_bubble_is_its_idle_share_of_the_busy_time() -> None:
    # 2 stages, 8 micro-batches: 1/8 of the compute and communication a step keeps busy.
    step = _step(
        plan=_plan(data_parallel_size=4, pipeline_model_parallel_size=2, global_batch_size=32)
    )
    busy = step.compute.magnitude + step.communication.magnitude
    assert step.bubble.magnitude == pytest.approx(busy / 8)


def test_a_run_reports_its_tokens_over_its_time_as_throughput() -> None:
    cluster, placement = _node()
    plan = _plan()
    args = (fixtures.tiny_dense_model(), plan, cluster, placement, fixtures.h100_calibration())
    run = _FAKE.training_run(*args, _tokens(plan.tokens_per_step * 10))
    assert run.steps == 10
    tokens = 10 * plan.tokens_per_step
    assert run.throughput.magnitude == pytest.approx(tokens / run.time.to(Unit.S).magnitude)


def _weights(model: ModelSpec) -> float:
    """The bytes of BF16 weights ``model``'s one pipeline stage holds, unsharded."""
    (stage,) = _FAKE.memory(model, _plan(), fixtures.one_node_cluster()).stages
    return stage.parameters.to(Unit.B).magnitude


def test_a_single_stage_holds_every_parameter_embedding_and_head_included() -> None:
    # 4 layers of 4 * 256^2 attention and 3 * 256 * 1024 MLP weights, and a 32,000 x 256
    # embedding and an untied output head of the same size, 2 bytes each.
    config = fixtures.tiny_dense_model().config
    assert isinstance(config, FrozenMap)
    untied = HuggingFaceModel(config=freeze_json({**config, "tie_word_embeddings": False}))
    parameters = 4 * (4 * 256**2 + 3 * 256 * 1024) + 2 * 32000 * 256
    assert _weights(untied) == pytest.approx(2 * parameters, rel=1e-12)


def test_the_fake_counts_a_tied_output_head_apart_from_the_embedding() -> None:
    # The tiny model ties its head to its embedding; the fake ignores that, in its count
    # (20,578,304, the "about 20.6M" of the fixture's docstring) and in its memory alike.
    tiny = fixtures.tiny_dense_model()
    assert isinstance(tiny.config, FrozenMap)
    assert tiny.config["tie_word_embeddings"] is True
    resolved = fixtures.default_proxy_training_resolution()
    assert resolved.proxy is not None
    assert resolved.proxy.model == tiny
    assert resolved.proxy_estimate is not None
    assert resolved.proxy_estimate.parameters.magnitude == 20_578_304
    untied = HuggingFaceModel(config=freeze_json({**tiny.config, "tie_word_embeddings": False}))
    assert _weights(tiny) == _weights(untied)


def test_activations_are_bytes_per_token_per_hidden_unit_per_layer() -> None:
    # Korthikanti et al.'s 10 + 24 bytes, no recomputation or tensor parallelism: 2 tokens
    # of 1024 per micro-batch, over the context ranks, 256 wide, 4 layers, 1 in flight.
    for cp in (1, 2):
        plan = _plan(
            data_parallel_size=8 // cp,
            context_parallel_size=cp,
            micro_batch_size=2,
            global_batch_size=64 // cp,
        )
        (stage,) = _FAKE.memory(
            fixtures.tiny_dense_model(), plan, fixtures.one_node_cluster()
        ).stages
        expected = 2 * 1024 / cp * 256 * (10 + 24) * 4
        assert stage.activations.to(Unit.B).magnitude == pytest.approx(expected)


def test_zero_shards_expert_state_over_every_data_parallel_rank_whatever_the_ep() -> None:
    # Under ZeRO-2, each of 8 data-parallel ranks holds 1/8 of the experts' gradients and
    # optimizer state, however many ways expert parallelism splits them; the weights stay whole.
    cluster = fixtures.one_node_cluster()
    stages = [
        _FAKE.memory(
            fixtures.moe_model(),
            _plan(expert_model_parallel_size=ep, zero_stage=2),
            cluster,
        ).peak
        for ep in (1, 2, 4, 8)
    ]
    for stage in stages[1:]:
        assert stage.gradients.magnitude == pytest.approx(stages[0].gradients.magnitude)
        assert stage.optimizer_state.magnitude == pytest.approx(stages[0].optimizer_state.magnitude)
    weights = [stage.parameters.magnitude for stage in stages]
    assert weights == sorted(weights, reverse=True)
    assert len(set(weights)) == 4


def _without_ffn_width(model: HuggingFaceModel) -> HuggingFaceModel:
    config = model.config
    assert isinstance(config, FrozenMap)
    return HuggingFaceModel(
        config=freeze_json({k: v for k, v in config.items() if k != "intermediate_size"})
    )


def test_an_ffn_width_not_given_is_four_times_the_hidden_width() -> None:
    tiny = fixtures.tiny_dense_model()  # its intermediate_size is 4 * its 256 hidden units
    assert _weights(_without_ffn_width(tiny)) == _weights(tiny)

    def factory(*knobs: ScalingKnob, ffn: int = 1024) -> FactoryModel:
        return FactoryModel(
            factory=FactoryRef("my_models.attention:build"),
            config=freeze_json({"d_model": 256, "n_layers": 4, "vocab": 32000, "d_ff": ffn}),
            scaling_knobs=(
                ScalingKnob(role=KnobRole.WIDTH, key="d_model"),
                ScalingKnob(role=KnobRole.DEPTH, key="n_layers"),
                ScalingKnob(role=KnobRole.VOCAB, key="vocab"),
                *knobs,
            ),
        )

    with_knob = factory(ScalingKnob(role=KnobRole.FFN, key="d_ff"))
    assert _weights(factory()) == _weights(with_knob)
    assert _weights(factory(ScalingKnob(role=KnobRole.FFN, key="d_ff"), ffn=512)) < (
        _weights(with_knob)
    )


def test_a_step_does_six_flop_per_active_parameter_per_token_and_a_run_its_steps_of_them() -> None:
    # The tiny model's 20,578,304 parameters, all active, over 64 sequences of 1024 tokens.
    cluster, placement = _node()
    plan = _plan()
    args = (fixtures.tiny_dense_model(), plan, cluster, placement, fixtures.h100_calibration())
    run = _FAKE.training_run(*args, _tokens(plan.tokens_per_step * 10))
    step_flop = 6 * 20_578_304 * 64 * 1024
    compute = run.step.compute.derivation
    assert compute is not None
    assert compute.inputs["flop"].to(Unit.FLOP).magnitude == step_flop
    assert run.flop.to(Unit.FLOP).magnitude == 10 * step_flop


def _factory_model(*knobs: ScalingKnob, **config: int) -> FactoryModel:
    return FactoryModel(
        factory=FactoryRef("my_models.attention:build"),
        config=freeze_json({"d_model": 256, "n_layers": 4, "vocab": 32000, **config}),
        scaling_knobs=(
            ScalingKnob(role=KnobRole.WIDTH, key="d_model"),
            ScalingKnob(role=KnobRole.DEPTH, key="n_layers"),
            ScalingKnob(role=KnobRole.VOCAB, key="vocab"),
            *knobs,
        ),
    )


def test_a_factory_model_has_full_attention_and_as_many_experts_as_its_knob_sets() -> None:
    # 4 layers of 4 * 256^2 attention weights (a key and a value head per query head) and
    # 3 * 256 * 1024 weights per MLP, one MLP without an experts knob, and a 32,000 x 256
    # embedding and output head; 2 bytes each.
    def weights(experts: int) -> float:
        return 2 * (4 * (4 * 256**2 + experts * 3 * 256 * 1024) + 2 * 32000 * 256)

    assert _weights(_factory_model()) == pytest.approx(weights(1), rel=1e-12)
    moe = _factory_model(ScalingKnob(role=KnobRole.EXPERTS, key="n_experts"), n_experts=4)
    assert _weights(moe) == pytest.approx(weights(4), rel=1e-12)


def test_a_config_without_key_value_heads_has_one_per_attention_head() -> None:
    tiny = fixtures.tiny_dense_model()  # 4 key-value heads, one per attention head
    config = tiny.config
    assert isinstance(config, FrozenMap)
    unset = HuggingFaceModel(
        config=freeze_json({k: v for k, v in config.items() if k != "num_key_value_heads"})
    )
    assert _weights(unset) == _weights(tiny)


def test_a_single_stage_holds_each_expert_once_beside_the_dense_weights() -> None:
    # Mixtral's 32 layers of 2 * 4096^2 query and output weights and 2 * 4096 * 1024 key
    # and value weights, 8 experts of 3 * 4096 * 14336, and a 32,000 x 4096 embedding and
    # head, 2 bytes each: an expert's MLP is not counted again as a dense one.
    attention = 2 * 4096**2 + 2 * 4096 * 1024
    parameters = 32 * (attention + 8 * 3 * 4096 * 14336) + 2 * 32000 * 4096
    assert _weights(fixtures.moe_model()) == pytest.approx(2 * parameters, rel=1e-12)
