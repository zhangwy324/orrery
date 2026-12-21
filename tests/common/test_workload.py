import pytest
from pydantic import JsonValue, TypeAdapter, ValidationError

from orrery.common import (
    FactoryModel,
    FactoryRef,
    HfDatasetId,
    HfModelId,
    HuggingFaceModel,
    KnobRole,
    ModelSpec,
    ParallelPlan,
    Precision,
    Recompute,
    ScalingKnob,
    check_round_trip,
    freeze_json,
)


def test_precisions_are_named_as_datasheets_name_them() -> None:
    names = {"fp32", "tf32", "bf16", "fp16", "fp8", "fp4", "int8", "int4"}
    assert {p.value for p in Precision} == names


def test_only_int8_and_int4_are_integer_precisions() -> None:
    assert [p for p in Precision if p.is_integer] == [Precision.INT8, Precision.INT4]


@pytest.mark.parametrize("ref", ["models.tiny:build", "a:b", "pkg.sub_mod.m2:make_model"])
def test_a_factory_reference_is_module_colon_function(ref: str) -> None:
    assert FactoryRef(ref) == ref


@pytest.mark.parametrize(
    "ref",
    ["build", "models.tiny", "a:b:c", "a.:b", "1a:b", "a:b()", "", "a :b", "import:x", "m:class"],
)
def test_a_malformed_factory_reference_is_refused(ref: str) -> None:
    with pytest.raises(ValueError, match="not a factory reference"):
        FactoryRef(ref)


def test_a_hugging_face_model_is_named_by_id_or_given_by_config() -> None:
    by_id = HuggingFaceModel(model_id=HfModelId("meta-llama/Meta-Llama-3-70B"))
    by_config = HuggingFaceModel(config=freeze_json({"model_type": "llama", "hidden_size": 64}))
    check_round_trip(by_id)
    check_round_trip(by_config)


@pytest.mark.parametrize(
    "fields",
    [{}, {"model_id": "gpt2", "config": {"model_type": "gpt2"}}],
)
def test_a_hugging_face_model_needs_exactly_one_source(fields: dict[str, JsonValue]) -> None:
    with pytest.raises(ValidationError, match="exactly one of model_id and config"):
        HuggingFaceModel.from_json_data(fields)


@pytest.mark.parametrize(
    "model_id",
    ["a/b/c", "has space", "", "org/", "..", "../x", "a/..", "a--b", "x.", "-x", "a" * 97],
)
def test_a_malformed_hugging_face_id_is_refused(model_id: str) -> None:
    with pytest.raises(ValueError, match="not a Hugging Face model id"):
        HfModelId(model_id)
    with pytest.raises(ValidationError, match="not a Hugging Face model id"):
        HuggingFaceModel.from_json_data({"model_id": model_id})


@pytest.mark.parametrize("config", [[1, 2], "llama", 3])
def test_a_hugging_face_config_must_be_an_object(config: JsonValue) -> None:
    with pytest.raises(ValidationError, match="config must be a JSON object"):
        HuggingFaceModel(config=freeze_json(config))


def _factory(config: JsonValue, *knobs: ScalingKnob) -> FactoryModel:
    return FactoryModel(
        factory=FactoryRef("models.tiny:build"), config=freeze_json(config), scaling_knobs=knobs
    )


def test_a_factory_model_names_its_scaling_knobs() -> None:
    model = _factory(
        {"d_model": 512, "n_layers": 8, "act": "gelu"},
        ScalingKnob(role=KnobRole.WIDTH, key="d_model"),
        ScalingKnob(role=KnobRole.DEPTH, key="n_layers"),
    )
    check_round_trip(model)


@pytest.mark.parametrize("value", [0, -1, "8", True, 8.0, None])
def test_a_scaling_knob_must_name_a_positive_integer(value: JsonValue) -> None:
    with pytest.raises(ValidationError, match="must be a positive integer in config"):
        _factory({"d_model": value}, ScalingKnob(role=KnobRole.WIDTH, key="d_model"))


def test_a_scaling_knob_must_name_a_config_key() -> None:
    with pytest.raises(ValidationError, match="names 'width_'"):
        _factory({"d_model": 512}, ScalingKnob(role=KnobRole.WIDTH, key="width_"))


def test_a_scaling_knob_role_appears_once() -> None:
    with pytest.raises(ValidationError, match="role appears more than once"):
        _factory(
            {"a": 1, "b": 2},
            ScalingKnob(role=KnobRole.WIDTH, key="a"),
            ScalingKnob(role=KnobRole.WIDTH, key="b"),
        )


def test_a_factory_config_must_be_an_object() -> None:
    with pytest.raises(ValidationError, match="config must be a JSON object"):
        _factory([512])


_MODEL_SPEC: TypeAdapter[HuggingFaceModel | FactoryModel] = TypeAdapter(ModelSpec)


def test_a_model_spec_is_read_as_the_kind_it_names() -> None:
    hf = _MODEL_SPEC.validate_json('{"kind": "huggingface", "model_id": "gpt2"}')
    factory = _MODEL_SPEC.validate_json(
        '{"kind": "factory", "factory": "m:build", "config": {"w": 4},'
        ' "scaling_knobs": [{"role": "width", "key": "w"}]}'
    )
    assert hf == HuggingFaceModel(model_id=HfModelId("gpt2"))
    assert isinstance(factory, FactoryModel)
    assert factory.scaling_knobs == (ScalingKnob(role=KnobRole.WIDTH, key="w"),)


def test_a_model_spec_of_unknown_kind_is_refused() -> None:
    # Told apart by kind, so the error names the tag rather than every member's fields.
    with pytest.raises(ValidationError, match="does not match any of the expected tags"):
        _MODEL_SPEC.validate_json('{"kind": "onnx", "model_id": "gpt2"}')


def _plan(**fields: object) -> ParallelPlan:
    base: dict[str, object] = {"micro_batch_size": 1, "global_batch_size": 8, "seq_length": 4096}
    return ParallelPlan.model_validate({**base, **fields})


def test_a_plan_counts_its_devices_and_accumulation_steps() -> None:
    plan = ParallelPlan(
        tensor_model_parallel_size=8,
        pipeline_model_parallel_size=4,
        virtual_pipeline_model_parallel_size=2,
        context_parallel_size=2,
        data_parallel_size=16,
        expert_model_parallel_size=8,
        sequence_parallel=True,
        zero_stage=1,
        micro_batch_size=2,
        global_batch_size=1024,
        seq_length=8192,
        recompute_granularity=Recompute.SELECTIVE,
        precision=Precision.FP8,
    )
    assert plan.world_size == 8 * 4 * 2 * 16
    assert plan.gradient_accumulation_steps == 1024 // (2 * 16)
    assert plan.tokens_per_step == 1024 * 8192
    check_round_trip(plan)


def test_a_plan_defaults_to_one_device_in_bf16() -> None:
    plan = _plan()
    assert (plan.world_size, plan.precision, plan.recompute_granularity) == (
        1,
        Precision.BF16,
        None,
    )


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"data_parallel_size": 3}, "is not a multiple of"),
        ({"micro_batch_size": 3}, "is not a multiple of"),
        ({"virtual_pipeline_model_parallel_size": 2}, "need pipeline parallelism"),
        ({"expert_model_parallel_size": 2}, "does not divide"),
        ({"data_parallel_size": 2, "expert_model_parallel_size": 4}, "does not divide"),
        ({"sequence_parallel": True}, "needs tensor parallelism"),
        ({"zero_stage": 4}, "zero_stage"),
        ({"zero_stage": -1}, "zero_stage"),
        (
            {"tensor_model_parallel_size": 2, "expert_model_parallel_size": 2},
            "does not divide",
        ),
        ({"tensor_model_parallel_size": 0}, "tensor_model_parallel_size"),
        ({"micro_batch_size": 0}, "micro_batch_size"),
        ({"seq_length": 0}, "seq_length"),
        ({"context_parallel_size": 3}, "4096 is not a multiple of 2 \\* context parallel = 6"),
        (
            {"seq_length": 4098, "context_parallel_size": 2},
            "4098 is not a multiple of 2 \\* context parallel = 4",
        ),
        (
            {"seq_length": 4098, "tensor_model_parallel_size": 4, "sequence_parallel": True},
            "4098 tokens do not split over 4 tensor-parallel ranks",
        ),
        (
            {
                "seq_length": 4096,
                "context_parallel_size": 1024,
                "tensor_model_parallel_size": 8,
                "sequence_parallel": True,
            },
            "4 tokens do not split over 8 tensor-parallel ranks",
        ),
    ],
)
def test_an_inconsistent_plan_is_refused(fields: dict[str, object], problem: str) -> None:
    with pytest.raises(ValidationError, match=problem):
        _plan(**fields)


def test_a_plan_needs_a_sequence_length() -> None:
    with pytest.raises(ValidationError, match="seq_length"):
        ParallelPlan(micro_batch_size=1, global_batch_size=8)  # pyright: ignore[reportCallIssue]


def test_a_sequence_splits_over_context_ranks_then_tensor_ranks() -> None:
    plan = _plan(
        seq_length=4096,
        context_parallel_size=4,
        tensor_model_parallel_size=8,
        sequence_parallel=True,
    )
    assert plan.tokens_per_step == 8 * 4096
    # Without sequence parallelism, the tensor ranks each hold the whole sequence.
    assert _plan(seq_length=4097, tensor_model_parallel_size=2).seq_length == 4097
    # Without context parallelism, the sequence is not cut into chunks.
    assert _plan(seq_length=4097).seq_length == 4097
    assert _plan(seq_length=4100, context_parallel_size=2).seq_length == 4100


def test_experts_may_be_spread_over_data_and_context_ranks() -> None:
    plan = _plan(data_parallel_size=2, context_parallel_size=2, expert_model_parallel_size=4)
    assert plan.expert_model_parallel_size == 4


def test_a_plan_is_read_from_json_strictly() -> None:
    with pytest.raises(ValidationError, match="tensor_model_parallel_size"):
        ParallelPlan.model_validate_json(
            '{"tensor_model_parallel_size": "8", "micro_batch_size": 1, "global_batch_size": 8,'
            ' "seq_length": 4096}'
        )
    plan = ParallelPlan.model_validate_json(
        '{"micro_batch_size": 1, "global_batch_size": 8, "seq_length": 4096,'
        ' "recompute_granularity": "full", "precision": "fp16"}'
    )
    assert (plan.recompute_granularity, plan.precision) == (Recompute.FULL, Precision.FP16)


@pytest.mark.parametrize(
    ("kind", "text"), [(FactoryRef, "models.tiny:build"), (HfModelId, "gpt2"), (HfDatasetId, "c4")]
)
def test_a_reference_or_hub_id_is_parsed_only_from_a_string(kind: type[str], text: str) -> None:
    adapter = TypeAdapter(kind)
    assert type(adapter.validate_python(text)) is kind
    with pytest.raises(ValidationError, match="Input should be a valid string"):
        adapter.validate_python(text.encode())


def test_a_hugging_face_model_id_is_parsed() -> None:
    model = HuggingFaceModel.model_validate_json('{"model_id": "Qwen/Qwen2.5-0.5B"}')
    assert type(model.model_id) is HfModelId
    assert HfModelId("meta-llama/Meta-Llama-3-70B") == "meta-llama/Meta-Llama-3-70B"
    for model_id in ("_x", "x_", "a/_b", "EleutherAI/gpt-neo-1.3B"):
        assert HfModelId(model_id) == model_id


def test_full_sharding_works_with_pipeline_parallelism() -> None:
    assert _plan(zero_stage=3, pipeline_model_parallel_size=2).zero_stage == 3
